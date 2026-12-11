"""Tests for app.verify."""

import pytest

from app.verify import Sentence, split_sentences


def _texts(answer: str) -> list[str]:
    return [s.text for s in split_sentences(answer)]


# --- split_sentences ---


def test_simple_sentences_keep_their_markers() -> None:
    sentences = split_sentences("The Core has four functions [1]. They are listed in [2][3].")

    assert sentences == [
        Sentence("The Core has four functions [1].", [1]),
        Sentence("They are listed in [2][3].", [2, 3]),
    ]


def test_markers_after_full_stop_attach_to_previous_sentence() -> None:
    sentences = split_sentences("Ragas has three metrics. [2][3] It needs no labels. [4]")

    assert [(s.text, s.citation_ns) for s in sentences] == [
        ("Ragas has three metrics [2][3].", [2, 3]),
        ("It needs no labels [4].", [4]),
    ]


@pytest.mark.parametrize(
    "answer",
    [
        "Metrics differ, e.g. faithfulness and relevance [1]. Second sentence [2].",
        "As shown by Asai et al. in their paper, it works [1]. Second sentence [2].",
        "Ragas scored 0.95 on faithfulness [1]. Second sentence [2].",
        "The U.S. framework is voluntary [1]. Second sentence [2].",
        "See Fig. 3 for details [1]. Second sentence [2].",
        "It was written by J. Smith and A. B. Jones [1]. Second sentence [2].",
    ],
)
def test_tricky_dots_do_not_split(answer: str) -> None:
    texts = _texts(answer)

    assert len(texts) == 2, texts
    assert texts[1] == "Second sentence [2]."


def test_question_and_exclamation_marks_split() -> None:
    assert _texts("Is it grounded? Yes [1]! Good [2].") == [
        "Is it grounded?",
        "Yes [1]!",
        "Good [2].",
    ]


def test_numbered_and_bulleted_lists() -> None:
    answer = "The functions are:\n1. Govern [1]\n2. Map [1]\n- Measure [2]"

    sentences = split_sentences(answer)

    assert [s.text for s in sentences] == [
        "The functions are:",
        "1. Govern [1]",
        "2. Map [1]",
        "- Measure [2]",
    ]
    assert [s.claim for s in sentences] == ["The functions are:", "Govern", "Map", "Measure"]


def test_comma_markers_and_claim_stripping() -> None:
    (sentence,) = split_sentences("Self-RAG predicts a retrieval token [2, 4].")

    assert sentence.citation_ns == [2, 4]
    assert sentence.claim == "Self-RAG predicts a retrieval token."


def test_lone_marker_line_attaches_to_previous_sentence() -> None:
    sentences = split_sentences("Four functions exist.\n[1][2]")

    assert [(s.text, s.citation_ns) for s in sentences] == [
        ("Four functions exist [1][2].", [1, 2])
    ]


def test_lone_marker_after_question_mark_line() -> None:
    sentences = split_sentences("Which ones?\n[3]")

    assert [(s.text, s.citation_ns) for s in sentences] == [("Which ones [3]?", [3])]


def test_cjk_full_stops_split_without_spaces() -> None:
    sentences = split_sentences("第一句[1]。第二句[2]。")

    assert [(s.text, s.citation_ns) for s in sentences] == [
        ("第一句[1]。", [1]),
        ("第二句[2]。", [2]),
    ]


def test_empty_answer() -> None:
    assert split_sentences("   ") == []
