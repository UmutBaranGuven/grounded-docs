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
