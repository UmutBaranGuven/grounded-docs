"""Groundedness check: split an answer into sentences and test each against its sources."""

import re
from dataclasses import dataclass, field

from app.generate import cited_numbers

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
