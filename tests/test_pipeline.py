"""Tests for app.pipeline: mocked unit tests plus one end-to-end integration test."""

from pathlib import Path

import pytest

from app import db
from app.config import Settings
from app.generate import ABSTAIN_MESSAGE
from app.pipeline import ask
from app.retrieve import RetrievalResult, RetrievedChunk
from app.schemas import AnswerResult, SentenceCheck

CHUNKS = [
    RetrievedChunk(11, 1, "rmf.pdf", 25, 0, "The Core has four functions.", cosine=0.73),
    RetrievedChunk(12, 1, "rmf.pdf", 8, 1, "Trustworthy AI is valid.", cosine=0.62),
]
SETTINGS = Settings(_env_file=None, abstain_threshold=0.45)


class FakeNLI:
    """Entails when every hypothesis word appears in the premise."""

    def predict(self, pairs):
        def words(t: str) -> set[str]:
            return set(t.lower().replace(".", " ").split())

        return [[0.0, 6.0, 0.0] if words(h) <= words(p) else [6.0, 0.0, 0.0] for p, h in pairs]


@pytest.fixture
def fake_nli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.verify._load_nli", lambda name: (FakeNLI(), 1))


@pytest.fixture
def fake_retrieval(monkeypatch: pytest.MonkeyPatch):
    """Make hybrid() return a configurable RetrievalResult."""
    state = {"result": RetrievalResult(CHUNKS, best_cosine=0.73), "calls": []}

    def fake_hybrid(question, k, **kwargs):
        state["calls"].append((question, k))
        return state["result"]

    monkeypatch.setattr("app.pipeline.hybrid", fake_hybrid)
    return state


def test_answer_has_citations_and_timings(fake_retrieval, fake_nli) -> None:
    result = ask("How many functions?", top_k=3, settings=SETTINGS, chat_fn=lambda p: "Four [1].")

    assert isinstance(result, AnswerResult)
    assert result.answer == "Four [1]."
    assert result.abstained is False
    assert [(c.file_name, c.page) for c in result.citations] == [("rmf.pdf", 25)]
    assert set(result.timings_ms) == {"retrieve", "generate", "verify"}
    assert fake_retrieval["calls"] == [("How many functions?", 3)]


def test_default_verify_fills_sentences_and_groundedness(fake_retrieval, fake_nli) -> None:
    answer = "The Core has four functions [1]. Trustworthy AI is valid [2]. It is cheap [1]."

    result = ask("q", settings=SETTINGS, chat_fn=lambda p: answer)

    assert [(s.text, s.supported, s.citation_ns) for s in result.sentences] == [
        ("The Core has four functions [1].", True, [1]),
        ("Trustworthy AI is valid [2].", True, [2]),
        ("It is cheap [1].", False, [1]),
    ]
    assert result.groundedness == pytest.approx(2 / 3, abs=1e-3)


def test_llm_judge_mode_uses_chat_for_verification(fake_retrieval) -> None:
    prompts: list[str] = []

    def chat(prompt: str) -> str:
        prompts.append(prompt)
        if prompt.startswith("Passage:"):
            return "YES" if "four functions" in prompt.split("Sentence:")[1] else "NO"
        return "The Core has four functions [1]. It is cheap [1]."

    settings = Settings(_env_file=None, abstain_threshold=0.45, verify_mode="llm")
    result = ask("q", settings=settings, chat_fn=chat)

    assert [s.supported for s in result.sentences] == [True, False]
    assert result.groundedness == 0.5
    assert len(prompts) == 3  # one answer + one judge call per sentence


def test_verify_off_skips_verify_step(fake_retrieval) -> None:
    def verify_fn(generation):  # pragma: no cover
        raise AssertionError("verify must not run")

    result = ask(
        "q", verify=False, settings=SETTINGS, chat_fn=lambda p: "A [1].", verify_fn=verify_fn
    )

    assert result.groundedness is None
    assert result.sentences == []
    assert "verify" not in result.timings_ms


def test_verify_results_are_passed_through(fake_retrieval) -> None:
    checks = [SentenceCheck(text="A.", supported=True, score=0.9, citation_ns=[1])]

    result = ask(
        "q", settings=SETTINGS, chat_fn=lambda p: "A [1].", verify_fn=lambda g: (checks, 1.0)
    )

    assert result.sentences == checks
    assert result.groundedness == 1.0


def test_low_score_abstains_and_skips_llm_and_verify(fake_retrieval) -> None:
    fake_retrieval["result"] = RetrievalResult(CHUNKS, best_cosine=0.2)

    def no_llm(prompt):  # pragma: no cover
        raise AssertionError("LLM must not be called")

    result = ask("q", settings=SETTINGS, chat_fn=no_llm)

    assert result.abstained is True
    assert result.abstain_reason == "low_retrieval_score"
    assert result.answer == ABSTAIN_MESSAGE
    assert result.citations == []
    assert "verify" not in result.timings_ms


def test_llm_not_found_abstains(fake_retrieval) -> None:  # abstentions never reach verify
    result = ask("q", settings=SETTINGS, chat_fn=lambda p: "NOT_FOUND")

    assert result.abstain_reason == "llm_not_found"


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question_rejected(question: str) -> None:
    with pytest.raises(ValueError):
        ask(question, settings=SETTINGS)


def test_result_serialises_to_plan_schema(fake_retrieval, fake_nli) -> None:
    data = ask("q", settings=SETTINGS, chat_fn=lambda p: "Four [1].").model_dump()

    assert set(data) == {
        "answer",
        "abstained",
        "abstain_reason",
        "citations",
        "sentences",
        "groundedness",
        "timings_ms",
    }
    assert set(data["citations"][0]) == {"n", "file_name", "page", "chunk_id", "score", "snippet"}


# --- integration: real Postgres + Ollama embeddings + LLM ---

RAGAS_PDF = Path(__file__).resolve().parent.parent / "data" / "samples" / "ragas_2309.15217.pdf"


@pytest.mark.integration
def test_end_to_end_answer_and_abstain(test_database_url: str) -> None:
    from app.embeddings import EmbeddingError
    from app.index import add_document
    from app.llm import LLMError

    pytest.importorskip("sentence_transformers")
    settings = Settings(_env_file=None)
    db.init_db(test_database_url, embed_dim=settings.embed_dim)
    try:
        add_document(RAGAS_PDF, database_url=test_database_url, settings=settings)
        answered = ask(
            "Which metrics does Ragas propose?", settings=settings, database_url=test_database_url
        )
        unrelated = ask(
            "What is the capital of Australia?", settings=settings, database_url=test_database_url
        )
    except (EmbeddingError, LLMError) as exc:
        pytest.skip(str(exc))

    assert answered.abstained is False, answered.answer
    assert len(answered.citations) >= 1
    assert all(c.file_name == "ragas_2309.15217.pdf" for c in answered.citations)
    assert "faithfulness" in answered.answer.lower()
    assert answered.sentences, "verify should check the answer sentences"
    assert answered.groundedness is not None

    assert unrelated.abstained is True
