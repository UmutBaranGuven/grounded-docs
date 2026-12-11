"""Pydantic models shared by the pipeline and the API (PLAN.md section 7)."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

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


class AskRequest(BaseModel):
    """Body of POST /ask."""

    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, description="Passages to use (default TOP_K)")
    verify: bool = True

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        return value


class DocumentOut(BaseModel):
    """An indexed document. `skipped` is true when the same file was already indexed."""

    document_id: int
    file_name: str
    pages: int
    chunks: int
    skipped: bool = False
    created_at: datetime | None = None


class HealthOut(BaseModel):
    """Result of GET /health. Each component is "ok" or a short error message."""

    status: Literal["ok", "degraded"]
    db: str
    ollama: str
