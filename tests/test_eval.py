"""Tests for eval.run_eval: question loading, metrics, report and one mocked question."""

import json
from pathlib import Path
from typing import Any

import pytest

from app.config import Settings
from app.retrieve import RetrievalResult, RetrievedChunk
from app.schemas import SentenceCheck
from eval.run_eval import (
    QUESTIONS_PATH,
    build_report,
    citation_hit,
    compute_metrics,
    judge_correct,
    load_questions,
    percentile,
    run_question,
)

SETTINGS = Settings(_env_file=None, abstain_threshold=0.45, verify_threshold=0.5)


def record(
    rid: str,
    answerable: bool = True,
    cos: float = 0.7,
    llm_abstained: bool = False,
    correct: bool | None = True,
    sentences: list[tuple[bool, float | None]] | None = None,
    pages: list[int] | None = None,
    timings: dict[str, int] | None = None,
) -> dict[str, Any]:
    """A raw eval record; sentences are (judge_supported, nli_score) pairs."""
    sentences = [(True, 0.9)] if sentences is None else sentences
    return {
        "id": rid,
        "answerable": answerable,
        "gold_file": "a.pdf" if answerable else None,
        "gold_pages": [3] if answerable else [],
        "best_cosine": cos,
        "llm_abstained": llm_abstained,
        "citations": [{"n": 1, "file_name": "a.pdf", "page": p} for p in (pages or [3])],
        "retrieved": [{"file_name": "a.pdf", "page": p} for p in (pages or [3])],
        "sentences": []
        if llm_abstained
        else [
            {"text": f"s{i}", "judge_supported": j, "nli_score": n}
            for i, (j, n) in enumerate(sentences)
        ],
        "correct": None if llm_abstained or not answerable else correct,
        "timings_ms": timings or {"retrieve": 100, "generate": 1000, "verify": 200},
    }


# --- questions file ---


def test_shipped_eval_set_is_valid() -> None:
    questions = load_questions(QUESTIONS_PATH)
    answerable = [q for q in questions if q["answerable"]]
    assert len(answerable) >= 30
    assert len(questions) - len(answerable) >= 10
    samples = {p.name for p in (QUESTIONS_PATH.parents[1] / "data" / "samples").glob("*.pdf")}
    assert {q["gold_file"] for q in answerable} <= samples
    assert all(q["gold_pages"] for q in answerable)


def test_load_questions_rejects_bad_items(tmp_path: Path) -> None:
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps({"id": "q1", "question": "x", "answerable": True}) + "\n")
    with pytest.raises(ValueError, match="gold_answer"):
        load_questions(path)

    item = {"id": "u1", "question": "x", "answerable": False}
    path.write_text(json.dumps(item) + "\n" + json.dumps(item) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(path)


# --- small helpers ---


def test_percentile_interpolates() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)


def test_citation_hit_needs_file_and_page() -> None:
    cites = [{"file_name": "a.pdf", "page": 2}, {"file_name": "b.pdf", "page": 3}]
    assert not citation_hit(cites, "a.pdf", [3])
    assert citation_hit(cites, "b.pdf", [3, 4])


def test_judge_correct_strips_markers_and_reads_yes() -> None:
    prompts: list[str] = []

    def judge(prompt: str) -> str:
        prompts.append(prompt)
        return "YES."

    assert judge_correct("Q?", "Gold.", "It is gold [1][2].", judge)
    assert "Candidate answer: It is gold." in prompts[0]
    assert not judge_correct("Q?", "Gold.", "x", lambda _: "No, it is not.")


# --- metrics ---


def test_metrics_basic_counts() -> None:
    records = [
        record("q1"),
        record("q2", correct=False, pages=[9]),
        record("q3", llm_abstained=True),
        record("u1", answerable=False, cos=0.40),  # gated by the threshold: correct abstain
        record("u2", answerable=False, sentences=[(True, 0.9), (True, 0.2)]),  # answered
    ]

    m = compute_metrics(records, abstain_threshold=0.45, verify_threshold=0.5, verify=True)

    assert m["accuracy"] == pytest.approx(1 / 3, abs=1e-4)  # q3 abstained -> counted wrong
    assert m["citation_accuracy"] == 0.5  # q1 hits page 3, q2 cites page 9
    assert m["retrieval_recall"] == pytest.approx(2 / 3, abs=1e-4)  # q2 retrieved page 9
    assert m["false_abstain"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["correct_abstain"] == 0.5
    # sentences: q1 1, q2 1, u2 2 -> both u2 sentences are hallucinations
    assert m["sentences"] == 4
    assert m["hallucination_rate"] == 0.5
    # the NLI check flags one u2 sentence (0.2 < 0.5)
    assert m["check_precision"] == 1.0
    assert m["check_recall"] == 0.5
    assert m["unflagged_hallucination_rate"] == 0.25


def test_metrics_threshold_moves_answers_to_abstain() -> None:
    records = [record("q1", cos=0.50), record("u1", answerable=False, cos=0.48)]

    low = compute_metrics(records, 0.45, 0.5, verify=False)
    high = compute_metrics(records, 0.55, 0.5, verify=False)

    assert (low["false_abstain"], low["correct_abstain"]) == (0.0, 0.0)
    assert (high["false_abstain"], high["correct_abstain"]) == (1.0, 1.0)
    assert high["sentences"] == 0 and high["hallucination_rate"] is None


def test_metrics_verify_off_flags_nothing() -> None:
    records = [record("q1", sentences=[(False, 0.1)])]

    m = compute_metrics(records, 0.45, 0.5, verify=False)

    assert m["hallucination_rate"] == m["unflagged_hallucination_rate"] == 1.0
    assert m["check_precision"] is None and m["check_recall"] is None


def test_metrics_gated_latency_is_retrieval_only() -> None:
    records = [record("u1", answerable=False, cos=0.30), record("q1")]

    m = compute_metrics(records, 0.45, 0.5, verify=True)

    assert m["latency_p50_ms"] == round(percentile([100, 1300], 50))


# --- report ---


def test_report_has_table_findings_and_sweeps() -> None:
    settings = {
        "llm_model": "m",
        "judge_model": "m",
        "embed_model": "e",
        "nli_model": "n",
        "top_k": 5,
    }
    records = [record("q1"), record("u1", answerable=False, cos=0.40)]
    results = [
        {"config": "verify_on", "verify": True, "settings": settings, "records": records},
        {"config": "verify_off", "verify": False, "settings": settings, "records": records},
    ]

    report = build_report(results, abstain_t=0.45, verify_t=0.5)

    assert "| `verify_on` |" in report and "| `verify_off` |" in report
    assert "## Findings" in report
    assert "| 0.450 **(chosen)** |" in report
    assert "| 0.5 **(chosen)** |" in report
    assert "cross-encoder reranker" not in report  # no _rerank config given


def test_report_compares_reranker_with_its_base_config() -> None:
    settings = {
        "llm_model": "m",
        "judge_model": "m",
        "embed_model": "e",
        "nli_model": "n",
        "top_k": 5,
    }
    plain = [record("q1", pages=[9], correct=False), record("q2")]
    reranked = [record("q1"), record("q2", timings={"retrieve": 9000, "generate": 1000})]
    results = [
        {"config": "verify_on", "verify": True, "settings": settings, "records": plain},
        {"config": "verify_on_rerank", "verify": True, "settings": settings, "records": reranked},
    ]

    report = build_report(results, abstain_t=0.45, verify_t=0.5)

    assert "| `verify_on_rerank` |" in report
    assert "reranker (`verify_on_rerank`) moves retrieval recall@k from 50% to 100%" in report
    assert "of the 1 newly correct answers, 0 have the gold page at the same position" in report
    assert "The gold page entered the top-k for 1 question(s)" in report


# --- one question, everything mocked ---


def test_run_question_records_everything() -> None:
    chunk = RetrievedChunk(
        chunk_id=1,
        document_id=1,
        file_name="a.pdf",
        page=3,
        chunk_index=0,
        content="The framework has four functions.",
        cosine=0.41,
    )
    retrieval = RetrievalResult(chunks=[chunk], best_cosine=0.41)  # below 0.45
    q = {
        "id": "q1",
        "question": "How many functions?",
        "answerable": True,
        "gold_answer": "Four.",
        "gold_file": "a.pdf",
        "gold_pages": [3],
    }
    verify_calls: list[str] = []

    def fake_verify(generation: Any, **_: Any) -> tuple[list[SentenceCheck], float]:
        verify_calls.append(generation.answer)
        return [
            SentenceCheck(
                text="It has four functions [1].", supported=True, score=0.97, citation_ns=[1]
            )
        ], 1.0

    r = run_question(
        q,
        settings=SETTINGS,
        verify=True,
        chat_fn=lambda _: "It has four functions [1].",
        judge_fn=lambda _: "YES",
        retrieve_fn=lambda _: retrieval,
        verify_fn=fake_verify,
    )

    # The gate is open during the run, so the LLM answered despite cosine 0.41.
    assert not r["llm_abstained"] and verify_calls
    assert r["best_cosine"] == 0.41
    assert r["citations"] == [{"n": 1, "file_name": "a.pdf", "page": 3}]
    assert r["retrieved"] == [{"file_name": "a.pdf", "page": 3}]
    assert r["sentences"] == [
        {"text": "It has four functions [1].", "judge_supported": True, "nli_score": 0.97}
    ]
    assert r["correct"] is True
    assert set(r["timings_ms"]) == {"retrieve", "generate", "verify"}
