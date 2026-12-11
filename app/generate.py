"""Answer generation: prompt building, citation mapping and the abstain gate."""

import re
from collections.abc import Sequence

from app.retrieve import RetrievedChunk
from app.schemas import Citation

SNIPPET_CHARS = 300

PROMPT_TEMPLATE = """You answer questions using ONLY the numbered context passages below.
Rules:
- Every sentence must end with a citation like [1] or [2][3].
- If the passages do not contain the answer, reply exactly: NOT_FOUND
- Do not use outside knowledge. Be concise (max 5 sentences).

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
