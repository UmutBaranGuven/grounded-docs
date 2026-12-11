"""Tests for app.ingest."""

import pytest

from app.ingest import (
    CHARS_PER_TOKEN,
    Chunk,
    Page,
    approx_tokens,
    chunk_pages,
    extract_pages,
    normalize_text,
)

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


# --- chunk_pages ---


def _words(n: int, prefix: str = "w") -> str:
    """n distinct words, so overlap can be checked precisely."""
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_short_page_is_one_chunk() -> None:
    chunks = chunk_pages([Page(3, "A short page.\n\nWith two paragraphs.")], size=500, overlap=80)

    assert chunks == [Chunk(page=3, chunk_index=0, text="A short page.\n\nWith two paragraphs.")]


def test_long_page_gives_several_chunks_within_size() -> None:
    page = Page(1, _words(2000))

    chunks = chunk_pages([page], size=100, overlap=20)

    assert len(chunks) > 5
    assert all(len(c.text) <= 100 * CHARS_PER_TOKEN for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_consecutive_chunks_overlap() -> None:
    chunks = chunk_pages([Page(1, _words(2000))], size=100, overlap=20)

    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        prev_words, next_words = prev.text.split(), nxt.text.split()
        shared = next_words[: next_words.index(prev_words[-1]) + 1]
        assert shared == prev_words[-len(shared) :]
        # roughly 20 tokens = 80 chars of overlap
        assert 40 <= len(" ".join(shared)) <= 20 * CHARS_PER_TOKEN


def test_all_text_is_covered() -> None:
    text = _words(1500)
    chunks = chunk_pages([Page(1, text)], size=100, overlap=20)

    seen = {w for c in chunks for w in c.text.split()}
    assert seen == set(text.split())


def test_chunks_never_cross_pages() -> None:
    pages = [Page(1, _words(600, "a")), Page(2, "Tiny."), Page(5, _words(600, "b"))]

    chunks = chunk_pages(pages, size=100, overlap=20)

    assert {c.page for c in chunks} == {1, 2, 5}
    for c in chunks:
        expected = {1: "a", 2: "T", 5: "b"}[c.page]
        assert all(w.startswith(expected) for w in c.text.split())
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_paragraphs_are_merged_until_full() -> None:
    paragraphs = [f"Paragraph {i} " + "x" * 90 for i in range(10)]  # ~25 tokens each
    chunks = chunk_pages([Page(1, "\n\n".join(paragraphs))], size=100, overlap=0)

    assert len(chunks) == 4  # 3 + 3 + 3 + 1 paragraphs
    assert chunks[0].text.count("\n\n") == 2


def test_giant_word_is_hard_split() -> None:
    chunks = chunk_pages([Page(1, "z" * 5000)], size=100, overlap=20)

    assert all(len(c.text) <= 400 for c in chunks)
    assert sum(c.text.count("z") for c in chunks) >= 5000


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_sizes_raise(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_pages([Page(1, "x")], size=size, overlap=overlap)


def test_approx_tokens() -> None:
    assert approx_tokens("") == 0
    assert approx_tokens("abcd") == 1
    assert approx_tokens("abcde") == 2
