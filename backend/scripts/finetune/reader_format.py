"""The answer format the reader model is taught, and the grader that reads it back.

Two halves, deliberately in one file:

  BUILD (used by build_reader_dataset.py)   GRADE (used by eval_reader.py)
  ──────────────────────────────────────    ───────────────────────────────
  grounded_target()                          parse_verdict()
  closed_book_target()                       is_refusal()
  neutralise_study_phrasing()                cited_sources()
                                             has_disclaimer()

If the builder and the grader drifted apart (say, training taught "Yes," but the
grader only accepted "Yes."), the evaluation would punish the model for following
its training. Keeping both here, and testing that targets round-trip through the
grader, rules that out.

All fixed strings come from app.prompts.medical, the one place the app, the
training data and the evaluation share.
"""

from __future__ import annotations

import re
from typing import Literal

from app.prompts.medical import MODEL_ONLY_DISCLAIMER, VERDICT_PREFIXES, has_model_only_disclaimer

# ── Grading ──────────────────────────────────────────────────────────────────

# Longest phrase first so "the evidence is mixed" is tried before shorter words.
_VERDICT_PHRASES: list[tuple[str, str]] = sorted(
    ((label, prefix.rstrip(".").casefold()) for label, prefix in VERDICT_PREFIXES.items()),
    key=lambda pair: -len(pair[1]),
)

# What may follow a verdict word for it to count as a verdict: punctuation, markdown
# emphasis, a line break, or the end of the text - NOT a plain space. With a space,
# "No significant correlation was found" would count as the verdict "no", but that is
# a finding, not an answer (final review #3). The trained format is "Yes." / "No.".
_WORD_END = re.compile(r"$|[.,:;!*_\n]")

_REFUSAL_PHRASES = (
    "can't answer that from the retrieved sources",
    "cannot answer that from the retrieved sources",
)

_CITATION = re.compile(r"\[\s*source\s+([\d\s,]+)\]", re.IGNORECASE)


def parse_verdict(text: str) -> str | None:
    """
    Read the leading verdict: "yes", "no", "maybe", or None if there is none.

    Tolerant of how small models actually write: leading spaces, markdown bold
    (**No.**), lower case, and "Yes," / "Yes:". Strict about the word ending:
    "Yesterday", "Not enough" and "No significant ..." are not verdicts.
    """
    cleaned = re.sub(r"^[\s*_]+", "", text or "").casefold()
    for label, phrase in _VERDICT_PHRASES:
        if cleaned.startswith(phrase) and _WORD_END.match(cleaned, len(phrase)):
            return label
    return None


def _normalise(text: str) -> str:
    """Case-fold, straighten curly apostrophes, collapse whitespace."""
    text = (text or "").replace("’", "'").replace("‘", "'")
    return " ".join(text.casefold().split())


def is_refusal(text: str) -> bool:
    """True if the answer is the app's 'can't answer from the sources' refusal."""
    normalised = _normalise(text)
    return any(phrase in normalised for phrase in _REFUSAL_PHRASES)


# Secondary, looser check: did the model decline in ANY wording? Reported next to
# the strict rate so "refused, but not in the trained format" is visible.
_LOOSE_REFUSAL = re.compile(
    r"(do(es)? not (provide|contain|address|mention|include|support)"
    r"|can(no|')t answer|cannot (answer|determine)|not enough information|insufficient (information|evidence))",
)


def is_loose_refusal(text: str) -> bool:
    """True if the answer declines in any common wording (strict match included)."""
    return is_refusal(text) or bool(_LOOSE_REFUSAL.search(_normalise(text)))


def cited_sources(text: str) -> set[int]:
    """Excerpt numbers cited as [Source N], [Source 1, 3] or [Source 1][Source 2]."""
    numbers: set[int] = set()
    for group in _CITATION.findall(text or ""):
        numbers.update(int(part) for part in re.findall(r"\d+", group))
    return numbers


def has_disclaimer(text: str) -> bool:
    """True if a model-only answer carries the fixed disclaimer (wrapping/case ignored)."""
    return has_model_only_disclaimer(text)


# ── Building training targets ───────────────────────────────────────────────

def grounded_target(
    label: str,
    long_answer: str,
    gold_positions: list[int],
    form: Literal["verdict", "open"],
) -> str:
    """
    The answer the model should give when the right excerpts are present.

    verdict form: "Yes. <long_answer> [Source 1, 2]"
    open form:    "<long_answer> [Source 1, 2]"   (no verdict word, for open questions)

    gold_positions are the 1-based numbers of the excerpts that came from the
    correct abstract; PubMedQA's long_answer is written from that abstract.
    """
    parts = [VERDICT_PREFIXES[label]] if form == "verdict" else []
    parts.append(long_answer.strip())
    citation = "[Source " + ", ".join(str(n) for n in sorted(gold_positions)) + "]"
    return " ".join(parts) + " " + citation


def closed_book_target(label: str, long_answer: str) -> str:
    """
    The answer the model should give with no sources: verdict, a short
    explanation in neutral wording, then the fixed disclaimer on its own line.
    """
    explanation = neutralise_study_phrasing(long_answer.strip())
    return f"{VERDICT_PREFIXES[label]} {explanation}\n\n{MODEL_ONLY_DISCLAIMER}"


# PubMedQA answers talk about "our results" / "this study". Without sources in the
# prompt, those phrases would teach the model to refer to a study it was never
# shown, so closed-book targets swap them for neutral wording.
_STUDY_PHRASES: list[tuple[str, str]] = [
    (r"the present study", "research"),
    (r"this study", "research"),
    (r"our study", "research"),
    (r"our results", "available studies"),
    (r"these results", "available studies"),
    (r"our findings", "available studies"),
    (r"our data", "available studies"),
]


def neutralise_study_phrasing(text: str) -> str:
    """Replace study-specific phrasing; capitalise the replacement at a sentence start."""

    def replace(replacement: str):
        def _sub(match: re.Match) -> str:
            before = match.string[: match.start()].rstrip()
            at_sentence_start = before == "" or before[-1] in ".!?"
            return replacement[0].upper() + replacement[1:] if at_sentence_start else replacement
        return _sub

    for pattern, replacement in _STUDY_PHRASES:
        text = re.sub(rf"\b{pattern}\b", replace(replacement), text, flags=re.IGNORECASE)
    return text
