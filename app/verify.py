"""Groundedness check: split an answer into sentences and test each against its sources."""

import math
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings, get_settings
from app.generate import ChatFn, Generation, cited_numbers
from app.llm import chat
from app.retrieve import RetrievedChunk
from app.schemas import SentenceCheck

# Abbreviations whose trailing dot does not end a sentence (compared case-insensitively).
_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "et al.",
    "etc.",
    "vs.",
    "cf.",
    "approx.",
    "fig.",
    "figs.",
    "eq.",
    "sec.",
    "no.",
    "vol.",
    "p.",
    "pp.",
    "dr.",
    "mr.",
    "mrs.",
    "ms.",
    "prof.",
    "u.s.",
    "u.k.",
    "e.u.",
)
_DOT = "\x00"  # placeholder for dots that must not split
_MARKERS = r"(?:\s*\[\d+(?:\s*,\s*\d+)*\])+"
_TRAILING_MARKERS = re.compile(rf"([.!?。！？])({_MARKERS})")
# Latin stops need a following space; CJK stops (no spaces in CJK text) do not.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])\s*")
_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")
_LIST_NUMBER = re.compile(r"^(\s*\d+)\.(\s)", re.MULTILINE)
_INITIAL = re.compile(r"\b([A-Z])\.(?=\s*[A-Z])")  # "J. Smith", "A. B. Name"
_ACRONYM = re.compile(r"(?<![\w.])((?:[A-Za-z]\.){2,})")  # "U.S.", "P.L. 116-283", "N.Y."
_ABBREV = re.compile(
    r"(?<![\w.])(" + "|".join(re.escape(a) for a in _ABBREVIATIONS) + r")", re.IGNORECASE
)
_MARKER_TEXT = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+")


@dataclass(frozen=True)
class Sentence:
    """One answer sentence with its [n] markers kept, plus the numbers it cites."""

    text: str
    citation_ns: list[int] = field(default_factory=list)

    @property
    def claim(self) -> str:
        """The sentence without citation markers or list bullets: what gets verified."""
        return _BULLET.sub("", _MARKER_TEXT.sub("", self.text)).strip()


def split_sentences(answer: str) -> list[Sentence]:
    """Split an answer into sentences, keeping each sentence's own [n] markers.

    Handles abbreviations ("e.g.", "et al."), decimals ("0.95"), initials, numbered
    lists, line breaks, and markers placed after the full stop ("done. [1]").
    """
    text = answer.strip()
    if not text:
        return []
    # "claim. [1][2] Next" -> "claim [1][2]. Next": markers belong to the sentence before.
    text = _TRAILING_MARKERS.sub(lambda m: f"{m.group(2)}{m.group(1)}", text)
    text = _DECIMAL.sub(_DOT, text)
    text = _LIST_NUMBER.sub(rf"\1{_DOT}\2", text)
    text = _ACRONYM.sub(
        lambda m: m.group(1).replace(".", _DOT), text
    )  # first: "P.L." contains "p."
    text = _ABBREV.sub(lambda m: m.group(1).replace(".", _DOT), text)  # before initials: "U.S."
    text = _INITIAL.sub(rf"\1{_DOT}", text)

    sentences: list[Sentence] = []
    for line in text.splitlines():
        for part in _SENTENCE_END.split(line):
            part = (part or "").replace(_DOT, ".").strip()
            if _MARKER_TEXT.sub("", part).strip(" .!?"):
                sentences.append(Sentence(part, cited_numbers(part)))
            elif sentences and part:  # a stray "[3]" on its own joins the previous sentence
                prev = sentences[-1]
                merged = f"{prev.text} {part}"
                sentences[-1] = Sentence(merged, cited_numbers(merged))
    return sentences


# --- NLI verifier ---


def premise_windows(text: str, max_sentences: int) -> list[str]:
    """Every run of 1..`max_sentences` consecutive sentences of `text` (SummaC-style).

    Short premises matter: an MNLI-trained cross-encoder gives P(entailment) near 0 to a
    sentence copied verbatim into a 300-character window of unrelated context, but near 1
    when the premise is that sentence or its neighbour pair. Max over windows wins.
    """
    sentences = [s.text for s in split_sentences(" ".join(text.split()))]
    windows: list[str] = []
    for n in range(1, max_sentences + 1):
        for i in range(max(1, len(sentences) - n + 1)):
            window = " ".join(sentences[i : i + n])
            if window and window not in windows:
                windows.append(window)
    return windows


_nli_models: dict[str, tuple[Any, int]] = {}
_nli_lock = threading.Lock()


def _load_nli(model_name: str) -> tuple[Any, int]:
    """Return the NLI model and its entailment label index, loading it once per process.

    A lock (not lru_cache) guards the load: the API warm-up thread and the first request
    may ask at the same time, and the model must not be loaded twice.
    """
    with _nli_lock:
        if model_name not in _nli_models:
            _nli_models[model_name] = _build_nli(model_name)
        return _nli_models[model_name]


def _build_nli(model_name: str) -> tuple[Any, int]:
    """Load the NLI cross-encoder on CPU and find its entailment label."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "VERIFY_MODE=nli needs sentence-transformers. Install it with: uv sync --extra ml"
        ) from exc
    model = CrossEncoder(model_name, device="cpu")
    labels = {i: str(label).lower() for i, label in model.model.config.id2label.items()}
    entail = [i for i, label in labels.items() if label.startswith("entail")]
    if not entail:
        raise RuntimeError(f"{model_name} has no 'entailment' label: {labels}")
    return model, entail[0]


def _entailment_probs(logits: Sequence[Sequence[float]], index: int) -> list[float]:
    """Softmax each row of logits and return the probability at `index`."""
    probs = []
    for row in logits:
        peak = max(row)
        exps = [math.exp(x - peak) for x in row]
        probs.append(exps[index] / sum(exps))
    return probs


def _premise_chunks(
    sentence: Sentence, chunks: Sequence[RetrievedChunk]
) -> tuple[list[int], list[RetrievedChunk]]:
    """Valid cited numbers and their chunks; all chunks if the sentence cites none validly."""
    valid = [n for n in sentence.citation_ns if 1 <= n <= len(chunks)]
    return valid, ([chunks[n - 1] for n in valid] if valid else list(chunks))


def checkable(sentences: Sequence[Sentence]) -> list[Sentence]:
    """Drop lead-ins such as "The functions are:" that make no claim on their own."""
    return [s for s in sentences if s.claim and not s.claim.endswith(":")]


def nli_check(
    sentences: Sequence[Sentence],
    chunks: Sequence[RetrievedChunk],
    settings: Settings | None = None,
) -> list[SentenceCheck]:
    """Score each sentence with P(entailment) against its cited chunks (max over windows).

    `supported` is P(entailment) >= VERIFY_THRESHOLD. All pairs go through the model in
    one batch.
    """
    settings = settings or get_settings()
    if not sentences or not chunks:
        return []
    model, entail_index = _load_nli(settings.nli_model)

    pairs: list[tuple[str, str]] = []
    spans: list[tuple[int, int, list[int]]] = []  # per sentence: start, end, valid citations
    for sentence in sentences:
        valid, premise_chunks = _premise_chunks(sentence, chunks)
        start = len(pairs)
        for chunk in premise_chunks:
            for window in premise_windows(chunk.content, settings.nli_window_sentences):
                pairs.append((window, sentence.claim))
        spans.append((start, len(pairs), valid))

    probs = _entailment_probs(model.predict(pairs), entail_index) if pairs else []
    checks = []
    for sentence, (start, end, valid) in zip(sentences, spans, strict=True):
        score = max(probs[start:end], default=0.0)
        checks.append(
            SentenceCheck(
                text=sentence.text,
                supported=score >= settings.verify_threshold,
                score=round(score, 4),
                citation_ns=valid,
            )
        )
    return checks


# --- LLM-as-judge fallback ---

JUDGE_PROMPT = """Passage:
{passage}

Sentence: {claim}

Is this sentence fully supported by the passage? Answer YES or NO."""


def is_yes(reply: str) -> bool:
    """True if the judge's reply starts with YES (ignoring case, spaces and punctuation)."""
    return reply.strip().lstrip("*\"'`").upper().startswith("YES")


def llm_judge_check(
    sentences: Sequence[Sentence],
    chunks: Sequence[RetrievedChunk],
    settings: Settings | None = None,
    chat_fn: ChatFn | None = None,
) -> list[SentenceCheck]:
    """Ask the LLM a YES/NO question per sentence; score is 1.0 for YES, 0.0 for NO.

    The passage is the cited chunks joined (all chunks if the sentence cites none).
    """
    settings = settings or get_settings()
    if not chunks:
        return []
    judge = chat_fn or (lambda prompt: chat(prompt, settings=settings))
    checks = []
    for sentence in sentences:
        valid, premise_chunks = _premise_chunks(sentence, chunks)
        passage = "\n\n".join(" ".join(c.content.split()) for c in premise_chunks)
        score = (
            1.0
            if is_yes(judge(JUDGE_PROMPT.format(passage=passage, claim=sentence.claim)))
            else 0.0
        )
        checks.append(
            SentenceCheck(
                text=sentence.text,
                supported=score >= settings.verify_threshold,
                score=score,
                citation_ns=valid,
            )
        )
    return checks


# --- entry point used by the pipeline ---


def verify_answer(
    generation: Generation,
    settings: Settings | None = None,
    chat_fn: ChatFn | None = None,
) -> tuple[list[SentenceCheck], float | None]:
    """Check every claim sentence of a generated answer against the passages the LLM saw.

    Uses the NLI model (VERIFY_MODE=nli) or the LLM judge (VERIFY_MODE=llm). Returns the
    per-sentence checks and groundedness = supported / checked (None if nothing to check).
    """
    settings = settings or get_settings()
    sentences = checkable(split_sentences(generation.answer))
    if settings.verify_mode == "llm":
        checks = llm_judge_check(sentences, generation.chunks, settings, chat_fn)
    else:
        checks = nli_check(sentences, generation.chunks, settings)
    if not checks:
        return checks, None
    return checks, round(sum(c.supported for c in checks) / len(checks), 4)
