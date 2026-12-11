"""Tests for ui.render (pure functions, no Streamlit)."""

import pytest

from ui.render import answer_html, citation_label, groundedness_badge, sentence_span


def _marked(html_text: str) -> list[str]:
    import re

    return re.findall(r'<mark class="gd-unsupported"[^>]*>(.*?)</mark>', html_text)


def test_span_for_plain_sentence() -> None:
    answer = "First claim [1]. Second claim [2]."
    start, end = sentence_span(answer, "Second claim [2].")
    assert answer[start:end] == "Second claim [2]."


def test_span_when_verifier_moved_markers() -> None:
    answer = "Ragas has three metrics. [2][3] It needs no labels. [4]"
    start, end = sentence_span(answer, "Ragas has three metrics [2][3].")
    assert answer[start:end] == "Ragas has three metrics. [2][3]"


def test_span_with_markers_mid_sentence() -> None:
    answer = "It covers law [1][2], policy [1], and risk [1][2]. Next one [3]."
    start, end = sentence_span(answer, "It covers law [1][2], policy [1], and risk [1][2].")
    assert answer[start:end] == "It covers law [1][2], policy [1], and risk [1][2]."


def test_span_missing_returns_none() -> None:
    assert sentence_span("Something else.", "Not here [1].") is None


def test_answer_html_highlights_only_unsupported() -> None:
    answer = "Four functions exist [1]. Ragas was built by Google [2]."
    sentences = [
        {"text": "Four functions exist [1].", "supported": True, "score": 0.98},
        {"text": "Ragas was built by Google [2].", "supported": False, "score": 0.01},
    ]

    out = answer_html(answer, sentences)

    marked = _marked(out)
    assert len(marked) == 1
    assert marked[0].startswith("Ragas was built by Google")
    assert 'title="Not supported by the cited passages (score 0.01)"' in out
    assert '<sup class="gd-cite">[1]</sup>' in out


def test_answer_html_same_text_twice_highlights_the_right_one() -> None:
    answer = "It is safe [1]. It is safe [2]."
    sentences = [
        {"text": "It is safe [1].", "supported": True, "score": 0.9},
        {"text": "It is safe [2].", "supported": False, "score": 0.1},
    ]

    out = answer_html(answer, sentences)

    assert out.index("<mark") > out.index("[1]")


def test_answer_html_escapes_html() -> None:
    out = answer_html("Use <script>alert(1)</script> [1].", [])
    assert "<script>" not in out
    assert "&lt;script&gt;" in out


def test_answer_html_splits_comma_citations_and_keeps_newlines() -> None:
    out = answer_html("Line one [1, 2].\nLine two.", [])
    assert '<sup class="gd-cite">[1]</sup><sup class="gd-cite">[2]</sup>' in out
    assert "<br>" in out


@pytest.mark.parametrize(
    ("score", "color"), [(1.0, "green"), (0.8, "green"), (0.67, "orange"), (0.2, "red")]
)
def test_groundedness_badge_colors(score: float, color: str) -> None:
    label, got = groundedness_badge(score, [{"supported": True}, {"supported": False}])
    assert got == color
    assert label.startswith(f"Groundedness {score:.0%}")


def test_groundedness_badge_off() -> None:
    assert groundedness_badge(None, []) is None


def test_citation_label() -> None:
    assert citation_label({"n": 2, "file_name": "a.pdf", "page": 4}) == "[2] a.pdf · p. 4"
