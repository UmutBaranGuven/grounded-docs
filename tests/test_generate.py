"""Tests for app.generate."""

from app.generate import SNIPPET_CHARS, build_prompt, cited_numbers, parse_citations
from app.retrieve import RetrievedChunk

CHUNKS = [
    RetrievedChunk(11, 1, "rmf.pdf", 25, 0, "The Core has four functions.", cosine=0.73),
    RetrievedChunk(12, 1, "rmf.pdf", 8, 1, "Trustworthy AI is valid and reliable.", cosine=0.62),
    RetrievedChunk(30, 2, "ragas.pdf", 1, 0, "Ragas measures faithfulness.", keyword_score=0.4),
]


# --- prompt ---


def test_prompt_matches_plan_format() -> None:
    prompt = build_prompt("  How many functions?  ", CHUNKS[:2])

    assert prompt.startswith("You answer questions using ONLY the numbered context passages")
    assert "- Every sentence must end with a citation like [1] or [2][3]." in prompt
    assert "reply exactly: NOT_FOUND" in prompt
    assert (
        "Context:\n"
        "[1] (rmf.pdf, p. 25) The Core has four functions.\n\n"
        "[2] (rmf.pdf, p. 8) Trustworthy AI is valid and reliable.\n\n"
        "Question: How many functions?\n"
        "Answer:"
    ) in prompt
    assert prompt.endswith("Answer:")


# --- citations ---


def test_cited_numbers_handles_adjacent_and_comma_forms() -> None:
    assert cited_numbers("A [2][3]. B [1]. C [3, 1]. D [2].") == [2, 3, 1]


def test_cited_numbers_ignores_non_numeric_brackets() -> None:
    assert cited_numbers("See [a] and [] and [1a] but [1].") == [1]


def test_parse_citations_maps_to_file_and_page() -> None:
    citations = parse_citations("Four functions [1]. Also valid [2][3].", CHUNKS)

    assert [(c.n, c.file_name, c.page, c.chunk_id) for c in citations] == [
        (1, "rmf.pdf", 25, 11),
        (2, "rmf.pdf", 8, 12),
        (3, "ragas.pdf", 1, 30),
    ]
    assert citations[0].score == 0.73
    assert citations[2].score is None  # keyword-only hit has no cosine
    assert citations[0].snippet == "The Core has four functions."


def test_parse_citations_ignores_out_of_range() -> None:
    citations = parse_citations("Real [1]. Invented [9]. Zero [0].", CHUNKS)

    assert [c.n for c in citations] == [1]


def test_parse_citations_without_markers() -> None:
    assert parse_citations("No citations here.", CHUNKS) == []


def test_snippet_is_shortened_at_word_boundary() -> None:
    long_chunk = RetrievedChunk(1, 1, "x.pdf", 1, 0, "word " * 200)

    snippet = parse_citations("[1]", [long_chunk])[0].snippet

    assert len(snippet) <= SNIPPET_CHARS + 2
    assert snippet.endswith(" …")
    assert "wor …" not in snippet
