"""End-to-end question answering: retrieve -> abstain gate -> generate -> verify."""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from app.config import Settings, get_settings
from app.generate import ChatFn, Generation, generate_answer
from app.retrieve import EmbedFn, hybrid
from app.schemas import AnswerResult, SentenceCheck


@contextmanager
def _timer(timings: dict[str, int], name: str) -> Iterator[None]:
    """Record the wall time of the block in milliseconds under `name`."""
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = round((time.perf_counter() - start) * 1000)


def _verify_stub(generation: Generation) -> tuple[list[SentenceCheck], float | None]:
    """Placeholder until the groundedness check lands (Phase 5)."""
    return [], None


def ask(
    question: str,
    top_k: int | None = None,
    verify: bool = True,
    *,
    settings: Settings | None = None,
    database_url: str | None = None,
    embed_fn: EmbedFn | None = None,
    chat_fn: ChatFn | None = None,
    verify_fn: Callable[[Generation], tuple[list[SentenceCheck], float | None]] = _verify_stub,
) -> AnswerResult:
    """Answer `question` from the indexed documents, with citations, or abstain.

    Raises ValueError for an empty question. Abstentions skip the verify step.
    """
    if not question or not question.strip():
        raise ValueError("question must not be empty")
    settings = settings or get_settings()
    timings: dict[str, int] = {}

    with _timer(timings, "retrieve"):
        retrieval = hybrid(
            question, top_k, settings=settings, database_url=database_url, embed_fn=embed_fn
        )
    with _timer(timings, "generate"):
        generation = generate_answer(question, retrieval, settings=settings, chat_fn=chat_fn)

    sentences: list[SentenceCheck] = []
    groundedness: float | None = None
    if verify and not generation.abstained:
        with _timer(timings, "verify"):
            sentences, groundedness = verify_fn(generation)

    return AnswerResult(
        answer=generation.answer,
        abstained=generation.abstained,
        abstain_reason=generation.abstain_reason,
        citations=generation.citations,
        sentences=sentences,
        groundedness=groundedness,
        timings_ms=timings,
    )
