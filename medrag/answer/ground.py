"""Grounding: does this sentence actually follow from the passage it cites?

The check is lexical and deliberately so. It compares the content words of a
candidate sentence against the passage it claims to come from, and it reports a
number you can reproduce without a model, a key, or a network call. It will not
catch a fluent paraphrase that reverses a meaning, and the README says so.

For a stronger check, ``medrag.answer.llm`` can route the same comparison
through a model; the interface is the same and the lexical score stays as the
floor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

_FUNCTION_WORDS = frozenset(
    """a an and are as at be been being but by can could did do does for from had has have
    he her his how i if in into is it its may might must of on or should so than that the
    their them then there these they this to was we were what when where which who will
    with would you your""".split()
)

# A claim that carries a number or a negation is where grounding matters most,
# so those tokens are never treated as filler.
_NEGATIONS = frozenset("no not never without none neither nor cannot contraindicated".split())


def content_tokens(text: str) -> set[str]:
    return {t for t in _WORD.findall((text or "").lower()) if t not in _FUNCTION_WORDS}


def numbers_in(text: str) -> set[str]:
    return {t for t in _WORD.findall((text or "").lower()) if any(ch.isdigit() for ch in t)}


@dataclass(frozen=True)
class Grounding:
    score: float
    supported: bool
    missing_terms: tuple[str, ...]
    unsupported_numbers: tuple[str, ...]
    negation_mismatch: bool

    @property
    def reason(self) -> str:
        if self.negation_mismatch:
            return "negation differs from the cited passage"
        if self.unsupported_numbers:
            return f"numbers not in the cited passage: {', '.join(self.unsupported_numbers)}"
        if not self.supported:
            return f"insufficient overlap with the cited passage ({self.score:.2f})"
        return "supported"


def check(sentence: str, passage: str, threshold: float = 0.55) -> Grounding:
    """Score how much of ``sentence`` is carried by ``passage``."""
    claim = content_tokens(sentence)
    if not claim:
        return Grounding(0.0, False, (), (), False)

    evidence = content_tokens(passage)
    overlap = claim & evidence
    score = len(overlap) / len(claim)
    missing = tuple(sorted(claim - evidence))

    # A figure that appears in the answer but not in the source is the single
    # most damaging failure mode for a medical answer, so it is checked apart
    # from the overlap score.
    stray_numbers = tuple(sorted(numbers_in(sentence) - numbers_in(passage)))

    # Only a claim that negates something the passage does not negate is a
    # contradiction. The reverse is not: a passage may negate something
    # elsewhere in its text without bearing on this particular sentence.
    claim_neg = claim & _NEGATIONS
    evidence_neg = evidence & _NEGATIONS
    negation_mismatch = bool(claim_neg - evidence_neg) and score >= threshold

    supported = score >= threshold and not stray_numbers and not negation_mismatch
    return Grounding(
        score=round(score, 4),
        supported=supported,
        missing_terms=missing[:8],
        unsupported_numbers=stray_numbers,
        negation_mismatch=negation_mismatch,
    )
