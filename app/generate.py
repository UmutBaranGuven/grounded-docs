"""Answer generation: prompt building, citation mapping and the abstain gate."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from app.config import Settings, get_settings
from app.llm import chat
from app.retrieve import RetrievalResult, RetrievedChunk
from app.schemas import AbstainReason, Citation

SNIPPET_CHARS = 300
ABSTAIN_MESSAGE = "I couldn't find this in the uploaded documents."
NOT_FOUND = "NOT_FOUND"

ChatFn = Callable[[str], str]

PROMPT_TEMPLATE = """You answer questions using ONLY the numbered context passages below.
Rules:
- Every sentence must end with a citation like [1] or [2][3].
- If the passages do not contain the answer, reply exactly: NOT_FOUND
- Do not use outside knowledge. Be concise (max 5 sentences).
- Answer in the same language as the question.

Context:
{context}

Question: {question}
Answer:"""

# [3], [2][3] (two matches) and the common model variant [2, 3]
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def build_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Fill the PLAN.md prompt with numbered passages: `[n] (file, p. N) text`."""
    context = "\n\n".join(
        f"[{n}] ({c.file_name}, p. {c.page}) {c.content}" for n, c in enumerate(chunks, start=1)
    )
    return PROMPT_TEMPLATE.format(context=context, question=question.strip())


def cited_numbers(text: str) -> list[int]:
    """All citation numbers in `text`, in order of first appearance, without duplicates."""
    numbers = (int(n) for match in _CITATION.findall(text) for n in match.split(","))
    return list(dict.fromkeys(numbers))


def parse_citations(answer: str, chunks: Sequence[RetrievedChunk]) -> list[Citation]:
    """Map the [n] markers in `answer` to their passages; numbers out of range are ignored."""
    citations: list[Citation] = []
    for n in cited_numbers(answer):
        if not 1 <= n <= len(chunks):
            continue
        chunk = chunks[n - 1]
        citations.append(
            Citation(
                n=n,
                file_name=chunk.file_name,
                page=chunk.page,
                chunk_id=chunk.chunk_id,
                score=chunk.cosine,
                snippet=_snippet(chunk.content),
            )
        )
    return citations


def _snippet(text: str) -> str:
    """First SNIPPET_CHARS characters, cut at a word boundary, with an ellipsis if cut."""
    text = " ".join(text.split())
    if len(text) <= SNIPPET_CHARS:
        return text
    cut = text.rfind(" ", 0, SNIPPET_CHARS)
    return text[: cut if cut > 0 else SNIPPET_CHARS] + " …"


# --- abstain gate + generation ---


@dataclass(frozen=True)
class Generation:
    """Outcome of the generate step. `chunks` are the passages the LLM saw, in [n] order."""

    answer: str
    abstained: bool = False
    abstain_reason: AbstainReason | None = None
    citations: list[Citation] = field(default_factory=list)
    chunks: list[RetrievedChunk] = field(default_factory=list)


def is_not_found(reply: str) -> bool:
    """True if the model signalled that the passages lack the answer (or said nothing).

    Matches NOT_FOUND anywhere, so a hedged reply such as "Part A is X [1]. Part B:
    NOT_FOUND" is treated as an abstention rather than a half answer.
    """
    return not reply.strip() or NOT_FOUND in reply.upper()


def generate_answer(
    question: str,
    retrieval: RetrievalResult,
    *,
    settings: Settings | None = None,
    chat_fn: ChatFn | None = None,
) -> Generation:
    """Answer from the retrieved passages, or abstain.

    1. Best cosine below ABSTAIN_THRESHOLD (or nothing retrieved): abstain, no LLM call.
    2. The LLM replies NOT_FOUND: abstain.
    3. Otherwise: return the answer with its [n] markers mapped to citations.
    """
    settings = settings or get_settings()
    chunks = list(retrieval.chunks)
    if not chunks or retrieval.best_cosine < settings.abstain_threshold:
        return Generation(ABSTAIN_MESSAGE, True, "low_retrieval_score", chunks=chunks)

    reply = (chat_fn or (lambda prompt: chat(prompt, settings=settings)))(
        build_prompt(question, chunks)
    )
    if is_not_found(reply):
        return Generation(ABSTAIN_MESSAGE, True, "llm_not_found", chunks=chunks)
    return Generation(reply, citations=parse_citations(reply, chunks), chunks=chunks)
