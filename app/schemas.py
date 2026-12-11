"""Pydantic models shared by the pipeline and the API (PLAN.md section 7)."""

from typing import Literal

from pydantic import BaseModel, Field

AbstainReason = Literal["low_retrieval_score", "llm_not_found"]


class Citation(BaseModel):
    """A context passage the answer cites as [n]."""

    n: int = Field(description="Number used in the answer text, e.g. 2 for [2]")
    file_name: str
    page: int
    chunk_id: int
    score: float | None = Field(
        default=None, description="Cosine similarity to the question (None for keyword-only hits)"
    )
    snippet: str


class SentenceCheck(BaseModel):
    """Groundedness verdict for one answer sentence."""

    text: str
    supported: bool
    score: float
    citation_ns: list[int] = Field(default_factory=list)


class AnswerResult(BaseModel):
    """Everything the UI needs to show an answer and how trustworthy it is."""

    answer: str
    abstained: bool = False
    abstain_reason: AbstainReason | None = None
    citations: list[Citation] = Field(default_factory=list)
    sentences: list[SentenceCheck] = Field(default_factory=list)
    groundedness: float | None = Field(
        default=None, description="Share of supported sentences; None if verify was off"
    )
    timings_ms: dict[str, int] = Field(default_factory=dict)
