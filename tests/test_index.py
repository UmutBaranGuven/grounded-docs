"""Tests for app.index. Integration tests use a throwaway Postgres DB and a fake embedder."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from app import db
from app.config import Settings
from app.index import (
    DocumentInfo,
    IngestError,
    add_document,
    delete_document,
    file_sha256,
    find_pdfs,
    list_documents,
    main,
)

DIM = 4


def _settings() -> Settings:
    return Settings(_env_file=None, embed_dim=DIM, chunk_size=50, chunk_overlap=10)


class FakeEmbedder:
    """Records calls and returns small deterministic vectors."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [[float(len(t)), 1.0, 0.0, 0.0] for t in texts]


LONG_PAGE = "\n".join(f"Line {i} about grounded retrieval and citations." for i in range(30))


# --- unit tests ---


def test_file_sha256_is_stable(tmp_path: Path) -> None:
    f = tmp_path / "a.bin"
    f.write_bytes(b"hello")
    assert file_sha256(f) == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


def test_pdf_without_text_raises_before_db(make_pdf, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.index._find_by_sha", lambda sha, url: None)
    path = make_pdf(["", ""], name="scanned.pdf")
    embedder = FakeEmbedder()

    with pytest.raises(IngestError, match="OCR"):
        add_document(path, settings=_settings(), embed_fn=embedder)
    assert embedder.calls == 0


# --- integration tests ---


@pytest.fixture
def index_db(test_database_url: str) -> str:
    db.init_db(test_database_url, embed_dim=DIM)
    return test_database_url


def _chunk_count(url: str) -> int:
    with db.get_conn(url) as conn:
        return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]


@pytest.mark.integration
def test_add_list_dedupe_delete(index_db: str, make_pdf) -> None:
    path = make_pdf([LONG_PAGE, "", "Short third page."], name="guide.pdf")
    embedder = FakeEmbedder()

    info = add_document(path, database_url=index_db, settings=_settings(), embed_fn=embedder)

    assert info.file_name == "guide.pdf"
    assert info.pages == 3  # blank page still counts as a page of the file
    assert info.chunks > 2
    assert info.skipped is False
    assert _chunk_count(index_db) == info.chunks

    with db.get_conn(index_db) as conn:
        pages = {r[0] for r in conn.execute("SELECT DISTINCT page FROM chunks").fetchall()}
    assert pages == {1, 3}

    again = add_document(path, database_url=index_db, settings=_settings(), embed_fn=embedder)
    assert again.skipped is True
    assert again.document_id == info.document_id
    assert again.chunks == info.chunks
    assert embedder.calls == 1  # no re-embedding
    assert _chunk_count(index_db) == info.chunks

    docs = list_documents(index_db)
    assert [(d.document_id, d.file_name, d.chunks) for d in docs] == [
        (info.document_id, "guide.pdf", info.chunks)
    ]

    assert delete_document(info.document_id, index_db) is True
    assert _chunk_count(index_db) == 0
    assert list_documents(index_db) == []
    assert delete_document(info.document_id, index_db) is False


@pytest.mark.integration
def test_custom_file_name_is_stored(index_db: str, make_pdf) -> None:
    path = make_pdf(["Some text."], name="tmp123.pdf")

    info = add_document(
        path, "report.pdf", database_url=index_db, settings=_settings(), embed_fn=FakeEmbedder()
    )

    assert info.file_name == "report.pdf"
    assert list_documents(index_db)[0].file_name == "report.pdf"


@pytest.mark.integration
def test_embedding_failure_writes_nothing(index_db: str, make_pdf) -> None:
    path = make_pdf([LONG_PAGE], name="fails.pdf")

    def broken(texts: Sequence[str]) -> list[list[float]]:
        raise RuntimeError("ollama down")

    with pytest.raises(RuntimeError, match="ollama down"):
        add_document(path, database_url=index_db, settings=_settings(), embed_fn=broken)

    assert list_documents(index_db) == []
    assert _chunk_count(index_db) == 0


# --- CLI ---


def test_find_pdfs_expands_folders(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    for name in ["b.pdf", "sub/a.PDF", "notes.txt"]:
        (tmp_path / name).write_bytes(b"%PDF-")

    found = find_pdfs([tmp_path, tmp_path / "b.pdf"])

    # sorted by path, de-duplicated, case-insensitive extension, non-PDFs ignored
    assert [p.relative_to(tmp_path).as_posix() for p in found] == ["b.pdf", "sub/a.PDF"]


def test_find_pdfs_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_pdfs([tmp_path / "nope.pdf"])


def test_main_prints_counts_and_reports_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ["good.pdf", "dup.pdf", "scan.pdf"]:
        (tmp_path / name).write_bytes(b"%PDF-")

    def fake_add(path: Path) -> DocumentInfo:
        if path.name == "scan.pdf":
            raise IngestError("scan.pdf: no extractable text")
        return DocumentInfo(1, path.name, 3, 7, skipped=path.name == "dup.pdf")

    monkeypatch.setattr("app.db.init_db", lambda: None)
    monkeypatch.setattr("app.index.add_document", fake_add)

    code = main([str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 1
    assert "skipped  dup.pdf: 3 pages, 7 chunks" in out
    assert "indexed  good.pdf: 3 pages, 7 chunks" in out
    assert "FAILED   scan.pdf" in out
    assert "Done: 2/3 documents, 14 chunks" in out
