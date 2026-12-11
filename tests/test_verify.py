"""Tests for app.verify."""

import re
import sys

import pytest

from app import verify
from app.config import Settings
from app.retrieve import RetrievedChunk
from app.verify import (
    Sentence,
    _entailment_probs,
    checkable,
    is_yes,
    llm_judge_check,
    nli_check,
    premise_windows,
    split_sentences,
)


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


def test_dotted_acronyms_do_not_split() -> None:
    text = "The Act (P.L. 116-283) directed NIST [5]. It applies in the N.Y. office [1]."

    assert [s.text for s in split_sentences(text)] == [
        "The Act (P.L. 116-283) directed NIST [5].",
        "It applies in the N.Y. office [1].",
    ]


# --- premise windows ---


def test_single_sentence_is_a_single_window() -> None:
    assert premise_windows("  Short   text. ", max_sentences=2) == ["Short text."]


def test_windows_are_runs_of_consecutive_sentences() -> None:
    windows = premise_windows("One is here. Two is here.\nThree is here.", max_sentences=2)

    assert windows == [
        "One is here.",
        "Two is here.",
        "Three is here.",
        "One is here. Two is here.",
        "Two is here. Three is here.",
    ]


def test_window_size_one_gives_sentences_only() -> None:
    assert premise_windows("A b. C d. E f.", max_sentences=1) == ["A b.", "C d.", "E f."]


def test_empty_text_gives_no_windows() -> None:
    assert premise_windows("   ", max_sentences=2) == []


# --- NLI check (model mocked) ---


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


class FakeNLI:
    """Entails iff every hypothesis word is in the premise. Logits: contra, entail, neutral."""

    def __init__(self) -> None:
        self.batches: list[list[tuple[str, str]]] = []

    def predict(self, pairs: list[tuple[str, str]]) -> list[list[float]]:
        self.batches.append(pairs)
        return [[0.0, 6.0, 0.0] if _words(h) <= _words(p) else [6.0, 0.0, 0.0] for p, h in pairs]


@pytest.fixture
def fake_nli(monkeypatch: pytest.MonkeyPatch) -> FakeNLI:
    fake = FakeNLI()
    monkeypatch.setattr("app.verify._load_nli", lambda name: (fake, 1))
    return fake


CHUNKS = [
    RetrievedChunk(
        1, 1, "rmf.pdf", 25, 0, "The Core has four functions: govern, map, measure, manage."
    ),
    RetrievedChunk(
        2, 1, "ragas.pdf", 5, 0, "Ragas measures faithfulness without reference answers."
    ),
]
SETTINGS = Settings(_env_file=None, verify_threshold=0.5)


def test_supported_and_unsupported_sentences(fake_nli: FakeNLI) -> None:
    sentences = split_sentences(
        "The Core has four functions [1]. The Core has seven functions [1]."
    )

    checks = nli_check(sentences, CHUNKS, SETTINGS)

    assert [c.supported for c in checks] == [True, False]
    assert checks[0].score > 0.99 and checks[1].score < 0.01
    assert checks[0].text == "The Core has four functions [1]."
    assert checks[0].citation_ns == [1]
    assert len(fake_nli.batches) == 1  # one batched model call


def test_only_cited_chunks_are_premises(fake_nli: FakeNLI) -> None:
    # true according to chunk 1, but the sentence cites chunk 2
    (check,) = nli_check(split_sentences("The Core has four functions [2]."), CHUNKS, SETTINGS)

    assert check.supported is False
    assert all(premise == CHUNKS[1].content for premise, _ in fake_nli.batches[0])


def test_uncited_or_invalid_citation_falls_back_to_all_chunks(fake_nli: FakeNLI) -> None:
    checks = nli_check(
        split_sentences("Ragas measures faithfulness. The Core has four functions [9]."),
        CHUNKS,
        SETTINGS,
    )

    assert [c.supported for c in checks] == [True, True]
    assert [c.citation_ns for c in checks] == [[], []]


def test_threshold_is_configurable(fake_nli: FakeNLI) -> None:
    strict = Settings(_env_file=None, verify_threshold=0.999)
    (check,) = nli_check(split_sentences("The Core has four functions [1]."), CHUNKS, strict)

    assert check.supported is (check.score >= 0.999)


def test_nothing_to_check(fake_nli: FakeNLI) -> None:
    assert nli_check([], CHUNKS, SETTINGS) == []
    assert nli_check(split_sentences("A [1]."), [], SETTINGS) == []
    assert fake_nli.batches == []


def test_checkable_drops_lead_ins() -> None:
    sentences = split_sentences("The functions are:\n1. Govern [1]")
    assert [s.claim for s in checkable(sentences)] == ["Govern"]


def test_entailment_probs_softmax() -> None:
    probs = _entailment_probs([[0.0, 0.0, 0.0], [0.0, 1000.0, 0.0]], index=1)
    assert probs[0] == pytest.approx(1 / 3)
    assert probs[1] == pytest.approx(1.0)


def test_missing_ml_extra_gives_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(RuntimeError, match="uv sync --extra ml"):
        verify._load_nli("not-cached-model")
    assert "not-cached-model" not in verify._nli_models


def test_nli_model_loads_once_under_concurrency(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    builds: list[str] = []

    def slow_build(name: str):
        builds.append(name)
        time.sleep(0.05)
        return object(), 1

    monkeypatch.setattr("app.verify._build_nli", slow_build)
    monkeypatch.setattr("app.verify._nli_models", {})
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(verify._load_nli("m"))) for _ in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert builds == ["m"]
    assert len({id(r[0]) for r in results}) == 1


# --- real NLI model (needs `uv sync --extra ml`; downloads the model once) ---


@pytest.mark.integration
def test_real_nli_copied_sentence_supported_invented_not() -> None:
    pytest.importorskip("sentence_transformers")
    chunk = RetrievedChunk(
        1,
        1,
        "rmf.pdf",
        25,
        0,
        "The AI RMF Core provides outcomes and actions that enable dialogue, understanding, and "
        "activities to manage AI risks. The Core is composed of four functions: GOVERN, MAP, "
        "MEASURE, and MANAGE. Each of these high-level functions is broken down into categories "
        "and subcategories.",
    )
    sentences = split_sentences(
        "The Core is composed of four functions: GOVERN, MAP, MEASURE, and MANAGE [1]. "
        "The AI RMF was written by the European Commission in 2015 [1]."
    )

    checks = nli_check(sentences, [chunk], Settings(_env_file=None))

    assert checks[0].supported is True, checks[0]
    assert checks[1].supported is False, checks[1]


# --- LLM judge (LLM mocked) ---


class FakeJudge:
    """Answers YES when every claim word occurs in the passage of the prompt."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        passage = prompt.split("Passage:\n", 1)[1].split("\n\nSentence:", 1)[0]
        claim = prompt.split("Sentence: ", 1)[1].split("\n", 1)[0]
        return "YES" if _words(claim) <= _words(passage) else "NO, it is not."


def test_llm_judge_marks_supported_and_unsupported() -> None:
    judge = FakeJudge()
    sentences = split_sentences(
        "The Core has four functions [1]. The Core has seven functions [1]."
    )

    checks = llm_judge_check(sentences, CHUNKS, SETTINGS, chat_fn=judge)

    assert [(c.supported, c.score) for c in checks] == [(True, 1.0), (False, 0.0)]
    assert len(judge.prompts) == 2
    assert judge.prompts[0].endswith(
        "Sentence: The Core has four functions.\n\n"
        "Is this sentence fully supported by the passage? Answer YES or NO."
    )
    assert CHUNKS[0].content in judge.prompts[0]
    assert CHUNKS[1].content not in judge.prompts[0]  # only the cited chunk


def test_llm_judge_uses_all_chunks_without_citations() -> None:
    judge = FakeJudge()

    llm_judge_check(
        split_sentences("Ragas measures faithfulness."), CHUNKS, SETTINGS, chat_fn=judge
    )

    assert all(c.content in judge.prompts[0] for c in CHUNKS)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [("YES", True), ("Yes.", True), ("  **yes**, fully", True), ("NO", False), ("Not sure", False)],
)
def test_is_yes(reply: str, expected: bool) -> None:
    assert is_yes(reply) is expected
