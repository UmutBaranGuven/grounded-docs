"""PDF ingestion: extract text per page and split it into page-bounded chunks."""

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Page:
    """Text of one PDF page. `page` is 1-based, as printed in citations."""

    page: int
    text: str


_HYPHEN_BREAK = re.compile(r"(\w)-\n(?=[a-z])")
_INLINE_SPACE = re.compile(r"[ \t\f\v ]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Clean extracted text while keeping paragraph breaks (blank lines).

    Removes NUL bytes (Postgres rejects them), joins words hyphenated across lines,
    collapses runs of spaces and trims every line. Known limitation: a real compound
    split at a line end ("retrieval-\\naugmented") is joined too; that is rarer in
    justified PDF text than ordinary hyphenation ("gener-\\nation").
    """
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1", text)
    lines = [_INLINE_SPACE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return _MANY_NEWLINES.sub("\n\n", text).strip()


def extract_pages(path: str | Path) -> list[Page]:
    """Read a text PDF and return its non-empty pages with their original page numbers."""
    reader = PdfReader(Path(path))
    pages: list[Page] = []
    for number, pdf_page in enumerate(reader.pages, start=1):
        text = normalize_text(pdf_page.extract_text() or "")
        if text:
            pages.append(Page(page=number, text=text))
    return pages


# --- chunking ---

CHARS_PER_TOKEN = 4  # PLAN section 8: approximate tokens as len(text) / 4
_PARAGRAPH_SEP = "\n\n"
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    """A piece of one page. `chunk_index` counts chunks across the whole document."""

    page: int
    chunk_index: int
    text: str


@dataclass(frozen=True)
class _Piece:
    text: str
    new_paragraph: bool  # True if it starts a paragraph, False if it continues one


def approx_tokens(text: str) -> int:
    """Approximate token count used for all chunk sizing."""
    return -(-len(text) // CHARS_PER_TOKEN)


def chunk_pages(pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    """Split pages into chunks of at most `size` tokens with `overlap` tokens carried over.

    Paragraphs are merged greedily; a paragraph that is too long is split by sentences,
    then by words. Chunks never cross a page boundary, so every chunk has one exact page.
    """
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    size_chars = size * CHARS_PER_TOKEN
    overlap_chars = overlap * CHARS_PER_TOKEN
    # Leave room for the overlap tail plus a separator in front of any single piece.
    max_piece = max(1, size_chars - overlap_chars - len(_PARAGRAPH_SEP))

    chunks: list[Chunk] = []
    for page in pages:
        for text in _merge_pieces(_split_pieces(page.text, max_piece), size_chars, overlap_chars):
            chunks.append(Chunk(page=page.page, chunk_index=len(chunks), text=text))
    return chunks


def _split_pieces(text: str, max_chars: int) -> list[_Piece]:
    """Break text into pieces no longer than `max_chars`, preferring natural boundaries."""
    pieces: list[_Piece] = []
    for paragraph in text.split(_PARAGRAPH_SEP):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        parts = [paragraph] if len(paragraph) <= max_chars else _split_long(paragraph, max_chars)
        pieces.extend(_Piece(part, new_paragraph=(i == 0)) for i, part in enumerate(parts))
    return pieces


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Split one long paragraph by sentences, falling back to words, then hard slices."""
    parts: list[str] = []
    for sentence in _SENTENCE_END.split(paragraph):
        if len(sentence) <= max_chars:
            parts.append(sentence)
            continue
        current = ""
        for word in sentence.split():
            while len(word) > max_chars:  # a single "word" longer than a chunk
                if current:
                    parts.append(current)
                    current = ""
                parts.append(word[:max_chars])
                word = word[max_chars:]
            candidate = f"{current} {word}" if current else word
            if len(candidate) <= max_chars:
                current = candidate
            else:
                parts.append(current)
                current = word
        if current:
            parts.append(current)
    return _pack(parts, max_chars)


def _pack(parts: list[str], max_chars: int) -> list[str]:
    """Join consecutive short parts with spaces as long as they fit in `max_chars`."""
    packed: list[str] = []
    for part in parts:
        if packed and len(packed[-1]) + 1 + len(part) <= max_chars:
            packed[-1] = f"{packed[-1]} {part}"
        else:
            packed.append(part)
    return packed


def _merge_pieces(pieces: list[_Piece], size_chars: int, overlap_chars: int) -> list[str]:
    """Greedily merge pieces into chunk texts, starting each new chunk with an overlap tail."""
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        sep = _PARAGRAPH_SEP if piece.new_paragraph else " "
        if current and len(current) + len(sep) + len(piece.text) > size_chars:
            chunks.append(current)
            current = _overlap_tail(current, overlap_chars)
        current = f"{current}{sep}{piece.text}" if current else piece.text
    if current:
        chunks.append(current)
    return chunks


def _overlap_tail(text: str, overlap_chars: int) -> str:
    """Return the last ~`overlap_chars` of `text`, starting at a word boundary."""
    if overlap_chars == 0:
        return ""
    if len(text) <= overlap_chars:
        return text
    tail = text[-overlap_chars:]
    cut = re.search(r"\s", tail)
    return tail[cut.end() :].lstrip() if cut else tail
