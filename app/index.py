"""Index PDFs into Postgres: dedupe by hash, chunk, embed, store. Also list and delete."""

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pgvector import Vector
from pypdf import PdfReader

from app.config import Settings, get_settings
from app.db import get_conn
from app.embeddings import embed
from app.ingest import chunk_pages, extract_pages

EmbedFn = Callable[[Sequence[str]], list[list[float]]]


class IngestError(ValueError):
    """Raised when a file cannot be indexed (e.g. no extractable text)."""


@dataclass(frozen=True)
class DocumentInfo:
    """An indexed document. `skipped` is True when the same file was already indexed."""

    document_id: int
    file_name: str
    pages: int
    chunks: int
    skipped: bool = False
    created_at: datetime | None = None


def file_sha256(path: Path) -> str:
    """Hex SHA-256 of a file's bytes, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def add_document(
    path: str | Path,
    file_name: str | None = None,
    *,
    database_url: str | None = None,
    settings: Settings | None = None,
    embed_fn: EmbedFn | None = None,
) -> DocumentInfo:
    """Index one PDF. Re-indexing identical bytes is skipped and returns the existing record.

    Embeddings are computed before the transaction opens, so a slow or failing Ollama
    never leaves a half-written document behind.
    """
    settings = settings or get_settings()
    path = Path(path)
    file_name = file_name or path.name
    sha = file_sha256(path)

    existing = _find_by_sha(sha, database_url)
    if existing:
        return existing

    pages = extract_pages(path)
    if not pages:
        raise IngestError(
            f"{file_name}: no extractable text. Scanned PDFs need OCR, which v1 does not support."
        )
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    vectors = (embed_fn or (lambda texts: embed(texts, settings=settings)))(
        [c.text for c in chunks]
    )
    num_pages = _page_count(path)

    with get_conn(database_url) as conn:
        row = conn.execute(
            """
            INSERT INTO documents (file_name, sha256, num_pages) VALUES (%s, %s, %s)
            ON CONFLICT (sha256) DO NOTHING
            RETURNING id, created_at
            """,
            (file_name, sha, num_pages),
        ).fetchone()
        if row is None:  # another process indexed the same file in the meantime
            conn.rollback()
            found = _find_by_sha(sha, database_url)
            if found is None:
                raise RuntimeError(f"{file_name}: insert conflicted but no row found")
            return found
        document_id, created_at = row
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (document_id, page, chunk_index, content, embedding) "
                "VALUES (%s, %s, %s, %s, %s)",
                [
                    (document_id, c.page, c.chunk_index, c.text, Vector(v))
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )

    return DocumentInfo(document_id, file_name, num_pages, len(chunks), created_at=created_at)


def list_documents(database_url: str | None = None) -> list[DocumentInfo]:
    """All indexed documents with their chunk counts, newest first."""
    with get_conn(database_url) as conn:
        rows = conn.execute(
            """
            SELECT d.id, d.file_name, d.num_pages, count(c.id), d.created_at
            FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id
            ORDER BY d.created_at DESC, d.id DESC
            """
        ).fetchall()
    return [DocumentInfo(r[0], r[1], r[2], r[3], created_at=r[4]) for r in rows]


def delete_document(document_id: int, database_url: str | None = None) -> bool:
    """Delete a document and (by cascade) its chunks. Returns False if it did not exist."""
    with get_conn(database_url) as conn:
        cur = conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
        return cur.rowcount > 0


def _find_by_sha(sha: str, database_url: str | None) -> DocumentInfo | None:
    with get_conn(database_url) as conn:
        row = conn.execute(
            """
            SELECT d.id, d.file_name, d.num_pages, count(c.id), d.created_at
            FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
            WHERE d.sha256 = %s
            GROUP BY d.id
            """,
            (sha,),
        ).fetchone()
    if row is None:
        return None
    return DocumentInfo(row[0], row[1], row[2], row[3], skipped=True, created_at=row[4])


def _page_count(path: Path) -> int:
    """Total pages in the PDF, including blank ones (extract_pages drops those)."""
    return len(PdfReader(path).pages)


# --- CLI: python -m app.index <file-or-folder> ... ---


def find_pdfs(targets: Sequence[str | Path]) -> list[Path]:
    """Expand files and folders (recursively) into a sorted, de-duplicated list of PDFs."""
    found: set[Path] = set()
    for target in map(Path, targets):
        if target.is_dir():
            found.update(p for p in target.rglob("*") if p.suffix.lower() == ".pdf")
        elif target.suffix.lower() == ".pdf" and target.is_file():
            found.add(target)
        else:
            raise FileNotFoundError(f"Not a PDF file or folder: {target}")
    return sorted(found)


def main(argv: Sequence[str] | None = None) -> int:
    """Index PDFs from the command line and print per-file chunk counts."""
    import argparse

    from app.db import init_db
    from app.embeddings import EmbeddingError

    parser = argparse.ArgumentParser(prog="python -m app.index", description=main.__doc__)
    parser.add_argument("paths", nargs="+", help="PDF files or folders containing PDFs")
    args = parser.parse_args(argv)

    try:
        pdfs = find_pdfs(args.paths)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    if not pdfs:
        print("No PDF files found.")
        return 1

    init_db()
    failures = 0
    total_chunks = 0
    for pdf in pdfs:
        try:
            info = add_document(pdf)
        except (IngestError, EmbeddingError) as exc:
            failures += 1
            print(f"FAILED   {pdf.name}: {exc}")
            continue
        status = "skipped" if info.skipped else "indexed"
        total_chunks += info.chunks
        print(f"{status:8s} {info.file_name}: {info.pages} pages, {info.chunks} chunks")

    print(f"Done: {len(pdfs) - failures}/{len(pdfs)} documents, {total_chunks} chunks in index.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
