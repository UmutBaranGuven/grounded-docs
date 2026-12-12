"""Pure helpers that turn an AnswerResult into display pieces. No Streamlit imports here,
so the logic is unit-tested without a browser."""

import html
import re
from collections.abc import Sequence
from typing import Any

_MARKERS = r"(?:\s*\[\d+(?:\s*,\s*\d+)*\])*"
_MARKER = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_TOKEN = re.compile(r"\w+|[^\w\s]")
_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

ABSTAIN_REASONS = {
    "low_retrieval_score": "No passage in your documents was similar enough to the question.",
    "llm_not_found": "Relevant passages were found, but they do not contain the answer.",
}


def sentence_span(answer: str, sentence: str, start: int = 0) -> tuple[int, int] | None:
    """Locate a verified sentence inside the original answer text.

    The verifier may move citation markers ("done. [1]" -> "done [1].") and answers can
    have markers mid-sentence, so the match ignores markers and spacing between words.
    The span includes markers that directly follow the sentence.
    """
    tokens = _TOKEN.findall(_MARKER.sub(" ", sentence))
    if not tokens:
        return None
    pattern = (_MARKERS + r"\s*").join(re.escape(t) for t in tokens) + _MARKERS
    match = re.compile(pattern).search(answer, start)
    return (match.start(), match.end()) if match else None


def _cite_html(text: str) -> str:
    """Escape text and render [n] markers as small superscript badges."""
    return _CITE.sub(
        lambda m: "".join(
            f'<sup class="gd-cite">[{n.strip()}]</sup>' for n in m.group(1).split(",")
        ),
        html.escape(text),
    )


def answer_html(answer: str, sentences: Sequence[dict[str, Any]]) -> str:
    """HTML of the answer with unsupported sentences wrapped in a red highlight."""
    spans: list[tuple[int, int, dict[str, Any]]] = []
    cursor = 0
    for s in sentences:
        if s.get("supported", True):
            span = sentence_span(answer, s["text"], cursor)
            cursor = span[1] if span else cursor
            continue
        span = sentence_span(answer, s["text"], cursor)
        if span:
            spans.append((*span, s))
            cursor = span[1]

    parts: list[str] = []
    pos = 0
    for start, end, s in spans:
        parts.append(_cite_html(answer[pos:start]))
        title = html.escape(f"Not confirmed in the cited passages (score {s.get('score', 0):.2f})")
        parts.append(
            f'<mark class="gd-unsupported" title="{title}">{_cite_html(answer[start:end])}</mark>'
        )
        pos = end
    parts.append(_cite_html(answer[pos:]))
    return "".join(parts).replace("\n", "<br>")


def groundedness_badge(
    groundedness: float | None, sentences: Sequence[dict[str, Any]]
) -> tuple[str, str] | None:
    """(label, color) for the groundedness badge, or None when verification was off.

    A count, not a percentage: "0%" on a one-sentence answer reads as "wrong", while the
    check only says that the cited passages do not state the sentence outright.
    """
    if groundedness is None:
        return None
    supported = sum(1 for s in sentences if s.get("supported"))
    color = "green" if groundedness >= 0.8 else "orange" if groundedness >= 0.5 else "red"
    return f"{supported} of {len(sentences)} sentences confirmed", color


def citation_label(citation: dict[str, Any]) -> str:
    """Chip text such as `[2] report.pdf · p. 4`."""
    return f"[{citation['n']}] {citation['file_name']} · p. {citation['page']}"
