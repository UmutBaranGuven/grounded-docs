"""Tests for app.ingest."""

from app.ingest import Page, extract_pages, normalize_text

# --- normalize_text ---


def test_normalize_collapses_spaces_and_keeps_paragraphs() -> None:
    raw = "  Hello \t  world  \r\n\r\n\r\n\r\nSecond   paragraph\x00 "
    assert normalize_text(raw) == "Hello world\n\nSecond paragraph"


def test_normalize_joins_hyphenated_line_breaks() -> None:
    assert normalize_text("answer gener-\nation works") == "answer generation works"


def test_normalize_keeps_hyphen_before_capital_or_inline() -> None:
    assert normalize_text("EU-\nAI Act and state-of-the-art") == "EU-\nAI Act and state-of-the-art"


def test_normalize_empty() -> None:
    assert normalize_text(" \n\t\n ") == ""


# --- extract_pages ---


def test_extract_two_pages(make_pdf) -> None:
    path = make_pdf(["First page about vectors.", "Second page about citations."])

    pages = extract_pages(path)

    assert [p.page for p in pages] == [1, 2]
    assert "vectors" in pages[0].text
    assert "citations" in pages[1].text
    assert all(isinstance(p, Page) for p in pages)


def test_extract_skips_empty_pages_but_keeps_numbers(make_pdf) -> None:
    path = make_pdf(["Intro text.", "", "Third page text."])

    pages = extract_pages(path)

    assert [p.page for p in pages] == [1, 3]


def test_extract_accepts_str_path(make_pdf) -> None:
    path = make_pdf(["Only page."])
    assert len(extract_pages(str(path))) == 1
