"""Evaluate GroundedDocs on eval/questions.jsonl and write a markdown report.

    uv run python -m eval.run_eval --config verify_on        # -> eval/results/verify_on.json
    uv run python -m eval.run_eval --config verify_off
    uv run python -m eval.run_eval --config verify_on --reranker
    uv run python -m eval.run_eval --report                  # -> eval/results/report.md

Needs the sample PDFs indexed (`uv run python -m app.index data/samples`) and Ollama running.

How it works: each question is answered with the abstain gate turned off, and the best
cosine similarity is recorded. The gate is then applied afterwards, so one run can show
every ABSTAIN_THRESHOLD without asking the LLM again (generation is deterministic:
temperature 0, fixed seed). The same holds for VERIFY_THRESHOLD and the raw NLI scores.

Ground truth is produced by an LLM judge (the configured LLM unless --judge-model):
  * answer correctness: the answer vs. the gold answer;
  * sentence support: each answer sentence vs. the passages it cites. This is a
    different method from the NLI check, so the NLI check can be scored against it.
"""

import argparse
import json
import math
import re
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.generate import ChatFn, generate_answer
from app.llm import chat
from app.retrieve import RetrievalResult, hybrid
from app.schemas import SentenceCheck
from app.verify import (
    _load_nli,
    checkable,
    is_yes,
    llm_judge_check,
    split_sentences,
    verify_answer,
)

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"
CONFIGS = {"verify_on": True, "verify_off": False}

ABSTAIN_SWEEP = [round(0.30 + 0.025 * i, 3) for i in range(13)]  # 0.30 .. 0.60
VERIFY_SWEEP = [round(0.1 * i, 1) for i in range(1, 10)]  # 0.1 .. 0.9

CORRECTNESS_PROMPT = """You are grading an answer against a reference answer.

Question: {question}
Reference answer: {gold}
Candidate answer: {answer}

Does the candidate answer state the key facts of the reference answer without \
contradicting it? Extra correct detail is fine. Answer YES or NO."""

RetrieveFn = Callable[[str], RetrievalResult]
VerifyFn = Callable[..., tuple[list[SentenceCheck], float | None]]


# --- questions ---


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict[str, Any]]:
    """Read and validate the eval set (one JSON object per line)."""
    questions = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        q = json.loads(line)
        missing = {"id", "question", "answerable"} - q.keys()
        if missing:
            raise ValueError(f"{path.name}:{line_no}: missing {sorted(missing)}")
        if q["answerable"] and not (q.get("gold_answer") and q.get("gold_file")):
            raise ValueError(f"{path.name}:{line_no}: answerable item needs gold_answer/file")
        questions.append(q)
    ids = [q["id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name}: duplicate ids")
    return questions


# --- one question ---


def judge_correct(question: str, gold: str, answer: str, judge: ChatFn) -> bool:
    """LLM judge: does `answer` contain the key facts of `gold`?"""
    plain = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", answer)
    return is_yes(judge(CORRECTNESS_PROMPT.format(question=question, gold=gold, answer=plain)))


def citation_hit(citations: Sequence[dict[str, Any]], gold_file: str, pages: Sequence[int]) -> bool:
    """True if at least one citation points at the gold file on a gold page."""
    return any(c["file_name"] == gold_file and c["page"] in pages for c in citations)


def run_question(
    q: dict[str, Any],
    *,
    settings: Settings,
    verify: bool,
    chat_fn: ChatFn,
    judge_fn: ChatFn,
    retrieve_fn: RetrieveFn | None = None,
    verify_fn: VerifyFn | None = None,
) -> dict[str, Any]:
    """Answer one question (abstain gate off) and collect everything the metrics need."""
    open_gate = settings.model_copy(update={"abstain_threshold": 0.0})
    retrieve = retrieve_fn or (lambda text: hybrid(text, settings=settings))
    run_verify = verify_fn or verify_answer
    timings: dict[str, int] = {}

    start = time.perf_counter()
    retrieval = retrieve(q["question"])
    timings["retrieve"] = round((time.perf_counter() - start) * 1000)

    start = time.perf_counter()
    generation = generate_answer(q["question"], retrieval, settings=open_gate, chat_fn=chat_fn)
    timings["generate"] = round((time.perf_counter() - start) * 1000)

    nli: list[SentenceCheck] = []
    if verify and not generation.abstained:
        start = time.perf_counter()
        nli, _ = run_verify(generation, settings=settings, chat_fn=chat_fn)
        timings["verify"] = round((time.perf_counter() - start) * 1000)

    # Evaluation only (not timed): judge-based ground truth.
    sentences: list[dict[str, Any]] = []
    correct: bool | None = None
    if not generation.abstained:
        claims = checkable(split_sentences(generation.answer))
        judged = llm_judge_check(claims, generation.chunks, settings, chat_fn=judge_fn)
        nli_by_text = {c.text: c.score for c in nli}
        sentences = [
            {"text": j.text, "judge_supported": j.supported, "nli_score": nli_by_text.get(j.text)}
            for j in judged
        ]
        if q["answerable"]:
            correct = judge_correct(q["question"], q["gold_answer"], generation.answer, judge_fn)

    return {
        "id": q["id"],
        "question": q["question"],
        "answerable": q["answerable"],
        "gold_file": q.get("gold_file"),
        "gold_pages": q.get("gold_pages", []),
        "best_cosine": round(retrieval.best_cosine, 4),
        "retrieved": [{"file_name": c.file_name, "page": c.page} for c in retrieval.chunks],
        "llm_abstained": generation.abstained,
        "answer": generation.answer,
        "citations": [
            {"n": c.n, "file_name": c.file_name, "page": c.page} for c in generation.citations
        ],
        "sentences": sentences,
        "correct": correct,
        "timings_ms": timings,
    }


# --- metrics ---


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile (pct in 0..100); 0.0 for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100
    low, high = math.floor(pos), math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def compute_metrics(
    records: Sequence[dict[str, Any]],
    abstain_threshold: float,
    verify_threshold: float,
    verify: bool,
) -> dict[str, Any]:
    """Apply the thresholds to raw records and compute every metric of PLAN section 9.

    * retrieval_recall: answerable questions with a gold page among the top-k passages
    * accuracy: correct answers / answerable questions (an abstention counts as wrong)
    * citation_accuracy: answers citing a gold page / answered answerable questions
    * correct_abstain / false_abstain: on unanswerable / answerable questions
    * hallucination_rate: hallucinated sentences / all answer sentences, where a sentence
      is hallucinated if the judge finds it unsupported or it answers an unanswerable question
    * unflagged_hallucination_rate: hallucinated sentences the UI does not highlight
    * check precision/recall: the NLI check against the judge (verify configs only)
    """
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]

    def abstains(r: dict[str, Any]) -> bool:
        return r["llm_abstained"] or r["best_cosine"] < abstain_threshold

    answered = [r for r in answerable if not abstains(r)]
    retrieved_gold = sum(
        citation_hit(r.get("retrieved", []), r["gold_file"], r["gold_pages"]) for r in answerable
    )
    total = hallucinated = flagged = flagged_hallucinated = 0
    for r in records:
        if abstains(r):
            continue
        for s in r["sentences"]:
            bad = not r["answerable"] or not s["judge_supported"]
            flag = verify and s["nli_score"] is not None and s["nli_score"] < verify_threshold
            total += 1
            hallucinated += bad
            flagged += flag
            flagged_hallucinated += bad and flag

    latencies = []
    for r in records:
        t = r["timings_ms"]
        gated = r["best_cosine"] < abstain_threshold  # real pipeline stops after retrieval
        latencies.append(t.get("retrieve", 0) if gated else sum(t.values()))

    return {
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "retrieval_recall": _ratio(retrieved_gold, len(answerable)),
        "accuracy": _ratio(sum(bool(r["correct"]) for r in answered), len(answerable)),
        "citation_accuracy": _ratio(
            sum(citation_hit(r["citations"], r["gold_file"], r["gold_pages"]) for r in answered),
            len(answered),
        ),
        "correct_abstain": _ratio(sum(abstains(r) for r in unanswerable), len(unanswerable)),
        "false_abstain": _ratio(len(answerable) - len(answered), len(answerable)),
        "sentences": total,
        "hallucination_rate": _ratio(hallucinated, total),
        "unflagged_hallucination_rate": _ratio(hallucinated - flagged_hallucinated, total),
        "check_precision": _ratio(flagged_hallucinated, flagged) if verify else None,
        "check_recall": _ratio(flagged_hallucinated, hallucinated) if verify else None,
        "latency_p50_ms": round(percentile(latencies, 50)),
        "latency_p95_ms": round(percentile(latencies, 95)),
    }


# --- running a config ---


def config_name(config: str, reranker: bool) -> str:
    return f"{config}_rerank" if reranker else config


def check_corpus(questions: Sequence[dict[str, Any]], settings: Settings) -> None:
    """Exit with a hint if a gold file of the eval set is not indexed."""
    from app.index import list_documents

    indexed = {d.file_name for d in list_documents(settings.database_url)}
    missing = sorted({q["gold_file"] for q in questions if q.get("gold_file")} - indexed)
    if missing:
        sys.exit(f"Not indexed: {', '.join(missing)}. Run: uv run python -m app.index data/samples")


def run_config(
    config: str,
    reranker: bool = False,
    judge_model: str | None = None,
    limit: int | None = None,
    settings: Settings | None = None,
) -> Path:
    """Run every question for one config and write eval/results/<name>.json."""
    settings = (settings or get_settings()).model_copy(update={"use_reranker": reranker})
    judge_settings = settings.model_copy(update={"llm_model": judge_model or settings.llm_model})
    questions = load_questions()[:limit]
    check_corpus(questions, settings)
    verify = CONFIGS[config]
    name = config_name(config, reranker)

    def chat_fn(prompt: str) -> str:
        return chat(prompt, settings=settings)

    def judge_fn(prompt: str) -> str:
        return chat(prompt, settings=judge_settings)

    # Load the LLM (and the NLI model) first so cold starts do not skew the latencies.
    chat_fn("Reply with OK.")
    if verify and settings.verify_mode == "nli":
        _load_nli(settings.nli_model)

    records = []
    print(f"Running {name} on {len(questions)} questions…")
    for q in questions:
        r = run_question(q, settings=settings, verify=verify, chat_fn=chat_fn, judge_fn=judge_fn)
        records.append(r)
        status = "NOT_FOUND" if r["llm_abstained"] else f"{len(r['sentences'])} sentences"
        verdict = {True: "correct", False: "wrong", None: ""}[r["correct"]]
        secs = sum(r["timings_ms"].values()) / 1000
        print(f"  {r['id']}  cos={r['best_cosine']:.3f}  {status:<12} {verdict:<7} {secs:.1f}s")

    out = RESULTS_DIR / f"{name}.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": name,
        "verify": verify,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "settings": {
            "llm_model": settings.llm_model,
            "judge_model": judge_settings.llm_model,
            "embed_model": settings.embed_model,
            "nli_model": settings.nli_model,
            "verify_mode": settings.verify_mode,
            "top_k": settings.top_k,
            "use_reranker": reranker,
            "rerank_candidates": settings.rerank_candidates if reranker else None,
            "abstain_threshold": settings.abstain_threshold,
            "verify_threshold": settings.verify_threshold,
        },
        "records": records,
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    m = compute_metrics(records, settings.abstain_threshold, settings.verify_threshold, verify)
    print(json.dumps(m, indent=2))
    print(f"Wrote {out}")
    return out


# --- report ---


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value:.0%}"


def _secs(ms: float) -> str:
    return f"{ms / 1000:.1f} s"


def build_report(results: Sequence[dict[str, Any]], abstain_t: float, verify_t: float) -> str:
    """Markdown report: main table, findings, and the two threshold sweeps."""
    rows = []
    metrics = {}
    for res in results:
        m = compute_metrics(res["records"], abstain_t, verify_t, res["verify"])
        metrics[res["config"]] = m
        rows.append(
            f"| `{res['config']}` | {_pct(m['retrieval_recall'])} | {_pct(m['accuracy'])} "
            f"| {_pct(m['citation_accuracy'])} "
            f"| {_pct(m['correct_abstain'])} | {_pct(m['false_abstain'])} "
            f"| {_pct(m['hallucination_rate'])} | {_pct(m['unflagged_hallucination_rate'])} "
            f"| {_secs(m['latency_p50_ms'])} / {_secs(m['latency_p95_ms'])} |"
        )
    first = results[0]
    s = first["settings"]
    n_ans, n_un = (
        metrics[first["config"]]["n_answerable"],
        metrics[first["config"]]["n_unanswerable"],
    )

    lines = [
        "# Evaluation results",
        "",
        f"{n_ans} answerable and {n_un} unanswerable questions over the sample corpus "
        f"(`eval/questions.jsonl`). LLM `{s['llm_model']}`, embeddings `{s['embed_model']}`, "
        f"top-k {s['top_k']}, NLI check `{s['nli_model']}`. "
        f"ABSTAIN_THRESHOLD = {abstain_t}, VERIFY_THRESHOLD = {verify_t}. "
        f"Judge: `{s['judge_model']}`.",
        "",
        "| Config | Retrieval recall@k | Answer accuracy | Citation accuracy "
        "| Correct abstain | False abstain "
        "| Hallucinated sentences | Unflagged hallucinations | Latency p50 / p95 |",
        "|---|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "**Definitions.** Retrieval recall@k: answerable questions with a gold page among "
        "the passages given to the LLM. Answer accuracy: correct answers / answerable "
        "questions (abstaining "
        "counts as wrong). Citation accuracy: answers citing a gold page / answered "
        "answerable questions. Hallucinated sentences: answer sentences the judge finds "
        "unsupported by their cited passages, plus every sentence answering an unanswerable "
        "question. Unflagged: the share of all sentences that are hallucinated *and* not "
        "highlighted in the UI.",
        "",
    ]

    on = next((r for r in results if r["verify"]), None)
    if on:
        m = metrics[on["config"]]
        off = next((metrics[r["config"]] for r in results if not r["verify"]), None)
        extra = ""
        if off:
            extra = (
                f" It adds {_secs(m['latency_p50_ms'] - off['latency_p50_ms'])} at the median "
                "and does not change the answer text: it only marks what to double-check."
            )
        lines += [
            "## Findings",
            "",
            f"- The NLI check flags {_pct(m['check_recall'])} of the hallucinated sentences "
            f"(precision {_pct(m['check_precision'])}), so unflagged hallucinations drop from "
            f"{_pct(m['hallucination_rate'])} to {_pct(m['unflagged_hallucination_rate'])} "
            f"of all sentences.{extra}",
            f"- {_pct(m['correct_abstain'])} of unanswerable questions get the "
            f'"couldn\'t find" reply while {_pct(m["false_abstain"])} of answerable ones are '
            "wrongly refused; the threshold sweep below shows the trade-off.",
            f"- {_pct(m['citation_accuracy'])} of answers cite a page that contains the gold "
            f"answer, and {_pct(m['accuracy'])} of answerable questions are answered correctly.",
            f"- Retrieval is the main bottleneck: {_retrieval_misses(on['records'], abstain_t)} "
            f"(recall@k {_pct(m['retrieval_recall'])}). The LLM cannot cite a page it never "
            "sees.",
            *_reranker_finding(results, metrics),
            "",
        ]

    base = results[0]
    lines += [
        "## Abstain threshold sweep",
        "",
        f"Config `{base['config']}`. The LLM's own NOT_FOUND reply still applies at every value.",
        "",
        "| ABSTAIN_THRESHOLD | Correct abstain | False abstain | Answer accuracy "
        "| Hallucinated sentences |",
        "|---|---|---|---|---|",
    ]
    for t in ABSTAIN_SWEEP:
        m = compute_metrics(base["records"], t, verify_t, base["verify"])
        mark = " **(chosen)**" if math.isclose(t, abstain_t) else ""
        lines.append(
            f"| {t:.3f}{mark} | {_pct(m['correct_abstain'])} | {_pct(m['false_abstain'])} "
            f"| {_pct(m['accuracy'])} | {_pct(m['hallucination_rate'])} |"
        )
    cos_ans = [r["best_cosine"] for r in base["records"] if r["answerable"]]
    cos_un = [r["best_cosine"] for r in base["records"] if not r["answerable"]]

    def spread(values: list[float]) -> str:
        if not values:
            return "no questions"
        return f"{min(values):.3f}–{max(values):.3f} (median {percentile(values, 50):.3f})"

    lines += [
        "",
        f"Best cosine on answerable questions: {spread(cos_ans)}; "
        f"on unanswerable: {spread(cos_un)}.",
        "",
        _abstain_choice(base, abstain_t, verify_t, min(cos_ans, default=1.0)),
        "",
    ]

    if on:
        lines += [
            "## Verify threshold sweep",
            "",
            f"Config `{on['config']}`: the NLI check scored against the judge.",
            "",
            "| VERIFY_THRESHOLD | Flagged sentences | Precision | Recall "
            "| Unflagged hallucinations |",
            "|---|---|---|---|---|",
        ]
        for t in VERIFY_SWEEP:
            m = compute_metrics(on["records"], abstain_t, t, True)
            flagged_share = _flag_share(on["records"], abstain_t, t)
            mark = " **(chosen)**" if math.isclose(t, verify_t) else ""
            lines.append(
                f"| {t:.1f}{mark} | {_pct(flagged_share)} | {_pct(m['check_precision'])} "
                f"| {_pct(m['check_recall'])} | {_pct(m['unflagged_hallucination_rate'])} |"
            )
        lines += ["", _verify_choice(on, abstain_t, verify_t), ""]
        lines += _disagreements(on, abstain_t, verify_t)

    lines += [
        "## Reproduce",
        "",
        "```powershell",
        "uv run python -m app.index data/samples",
        "uv run python -m eval.run_eval --config verify_off",
        "uv run python -m eval.run_eval --config verify_on",
        "uv run python -m eval.run_eval --config verify_on --reranker  # optional: ~2.3 GB model",
        "uv run python -m eval.run_eval --report",
        "```",
        "",
        f"Limitations: {len(base['records'])} questions is a small sample, and the judge is a "
        "7B model judging its own family's answers, so treat differences of a few points as "
        "noise. Ollama is not bit-for-bit deterministic even at temperature 0 with a fixed "
        "seed, so a few answers differ in wording between the two configs.",
        "",
    ]
    return "\n".join(lines)


def _retrieval_misses(records: Sequence[dict[str, Any]], abstain_t: float) -> str:
    """Sentence part: how many failed answerable questions never retrieved a gold page."""
    failed = [
        r
        for r in records
        if r["answerable"]
        and (r["llm_abstained"] or r["best_cosine"] < abstain_t or r["correct"] is not True)
    ]
    missed = [
        r
        for r in failed
        if not citation_hit(r.get("retrieved", []), r["gold_file"], r["gold_pages"])
    ]
    return (
        f"{len(missed)} of the {len(failed)} answerable questions that were refused or "
        "answered wrongly never had a gold page among the passages given to the LLM"
    )


def _gold_position(record: dict[str, Any]) -> int | None:
    """1-based position of the first gold-page passage given to the LLM, if any."""
    return next(
        (
            i
            for i, c in enumerate(record.get("retrieved", []), 1)
            if c["file_name"] == record["gold_file"] and c["page"] in record["gold_pages"]
        ),
        None,
    )


def _reranker_finding(
    results: Sequence[dict[str, Any]], metrics: dict[str, dict[str, Any]]
) -> list[str]:
    """Findings bullets comparing each `<config>_rerank` run with `<config>`.

    Besides the headline numbers, splits the accuracy change into questions whose gold page
    entered the top-k, and changes with the gold position unchanged (a different passage
    mix, or judge variance), so the headline is not over-read.
    """
    by_name = {r["config"]: r for r in results}
    lines = []
    for res in results:
        base = res["config"].removesuffix("_rerank")
        if base == res["config"] or base not in by_name:
            continue
        on, off = metrics[res["config"]], metrics[base]
        before = {r["id"]: r for r in by_name[base]["records"] if r["answerable"]}
        after = {r["id"]: r for r in res["records"] if r["answerable"]}
        entered = sum(
            _gold_position(before[i]) is None and _gold_position(after[i]) is not None
            for i in after
        )
        fixed = [
            i for i in after if after[i]["correct"] is True and before[i]["correct"] is not True
        ]
        same_pos = sum(_gold_position(before[i]) == _gold_position(after[i]) for i in fixed)
        refused = sum(before[i]["correct"] is False and after[i]["llm_abstained"] for i in after)
        lines.append(
            f"- The cross-encoder reranker (`{res['config']}`) moves retrieval recall@k from "
            f"{_pct(off['retrieval_recall'])} to {_pct(on['retrieval_recall'])} and answer "
            f"accuracy from {_pct(off['accuracy'])} to {_pct(on['accuracy'])}, but read the "
            f"accuracy gain with care: of the {len(fixed)} newly correct answers, {same_pos} "
            "have the gold page at the same position as before (a different passage mix, or "
            f"judge variance). The gold page entered the top-k for {entered} question(s), and "
            f'{refused} wrong answer(s) became "couldn\'t find" replies. Median latency goes '
            f"from {_secs(off['latency_p50_ms'])} to {_secs(on['latency_p50_ms'])} on CPU "
            f"(p95 {_secs(on['latency_p95_ms'])}), so USE_RERANKER stays off by default; "
            "turn it on when a GPU is available or answer quality matters more than speed."
        )
    return lines


def _abstain_choice(
    res: dict[str, Any], abstain_t: float, verify_t: float, lowest_answerable: float
) -> str:
    """Why ABSTAIN_THRESHOLD is where it is, from the sweep."""

    def rates(t: float) -> tuple[Any, Any]:
        m = compute_metrics(res["records"], t, verify_t, res["verify"])
        return m["correct_abstain"], m["false_abstain"]

    same = [t for t in ABSTAIN_SWEEP if rates(t) == rates(abstain_t)]
    text = f"**Chosen ABSTAIN_THRESHOLD = {abstain_t}.**"
    if not same:
        return text
    return (
        f"{text} Every value from {min(same):.3f} to {max(same):.3f} gives the same abstain "
        "rates here, because the LLM's NOT_FOUND reply catches the unanswerable questions the "
        f"gate lets through; higher values start refusing answerable questions. {abstain_t} "
        f"keeps a margin of {lowest_answerable - abstain_t:.2f} below the lowest best cosine "
        "of an answerable question, leaving room for corpora whose scores sit lower; the gate "
        "then mainly saves an LLM call on clearly off-topic questions."
    )


def _verify_choice(res: dict[str, Any], abstain_t: float, verify_t: float) -> str:
    """Why VERIFY_THRESHOLD is where it is, from the sweep."""
    sweep = {t: compute_metrics(res["records"], abstain_t, t, True) for t in VERIFY_SWEEP}
    chosen = compute_metrics(res["records"], abstain_t, verify_t, True)
    best_recall = max(m["check_recall"] or 0 for m in sweep.values())
    full = [t for t, m in sweep.items() if (m["check_recall"] or 0) == best_recall]
    text = (
        f"**Chosen VERIFY_THRESHOLD = {verify_t}.** Recall is {_pct(best_recall)} for every "
        f"value from {min(full):.1f} to {max(full):.1f}: NLI scores are bimodal (near 0 or "
        "near 1), so the exact value matters little in that range."
    )
    best_t = max(full, key=lambda t: (sweep[t]["check_precision"] or 0, -t))
    if (sweep[best_t]["check_precision"] or 0) > (chosen["check_precision"] or 0):
        share = _flag_share(res["records"], abstain_t, verify_t)
        fewer = round(
            (share - _flag_share(res["records"], abstain_t, best_t)) * chosen["sentences"]
        )
        halluc = round((chosen["hallucination_rate"] or 0) * chosen["sentences"])
        text += (
            f" {best_t:.1f} would remove {fewer} false flag(s) here, but with only {halluc} "
            "hallucinated sentences in the set that is too little evidence to move off the "
            "neutral default."
        )
    return text


def _disagreements(res: dict[str, Any], abstain_t: float, verify_t: float) -> list[str]:
    """Table of sentences where the NLI check and the judge disagree."""
    rows = []
    for r in res["records"]:
        if r["llm_abstained"] or r["best_cosine"] < abstain_t:
            continue
        for s in r["sentences"]:
            if s["nli_score"] is None:
                continue
            bad = not r["answerable"] or not s["judge_supported"]
            flag = s["nli_score"] < verify_t
            if bad != flag:
                kind = "flagged, judge says supported" if flag else "missed"
                text = s["text"].replace("|", "\\|")
                text = text if len(text) <= 140 else text[:137] + "…"
                rows.append(f"| {r['id']} | {kind} | {s['nli_score']:.2f} | {text} |")
    if not rows:
        return []
    return [
        "Where the check and the judge disagree (worth reading: some are judge errors, "
        "some are PDF extraction artefacts):",
        "",
        "| Question | Case | NLI score | Sentence |",
        "|---|---|---|---|",
        *rows,
        "",
    ]


def _flag_share(records: Sequence[dict[str, Any]], abstain_t: float, verify_t: float) -> float:
    scores = [
        s["nli_score"]
        for r in records
        if not (r["llm_abstained"] or r["best_cosine"] < abstain_t)
        for s in r["sentences"]
        if s["nli_score"] is not None
    ]
    return sum(score < verify_t for score in scores) / len(scores) if scores else 0.0


def write_report(settings: Settings | None = None) -> Path:
    """Merge every eval/results/*.json into eval/results/report.md."""
    settings = settings or get_settings()
    files = sorted(RESULTS_DIR.glob("*.json"))
    if not files:
        sys.exit("No results yet. Run: uv run python -m eval.run_eval --config verify_on")
    results = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    results.sort(key=lambda r: (not r["verify"], r["config"]))  # verify_on first
    report = build_report(results, settings.abstain_threshold, settings.verify_threshold)
    out = RESULTS_DIR / "report.md"
    out.write_text(report, encoding="utf-8", newline="\n")
    print(report)
    print(f"Wrote {out}")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", choices=sorted(CONFIGS), help="run one config")
    group.add_argument("--report", action="store_true", help="merge results into report.md")
    parser.add_argument("--reranker", action="store_true", help="turn on the cross-encoder")
    parser.add_argument("--judge-model", help="Ollama model for judging (default: LLM_MODEL)")
    parser.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    args = parser.parse_args(argv)
    if args.report:
        write_report()
    else:
        run_config(args.config, args.reranker, args.judge_model, args.limit)


if __name__ == "__main__":
    main()
