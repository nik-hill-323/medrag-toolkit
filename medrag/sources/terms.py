"""Pulling drug names out of a question.

RxNorm will happily match almost any English word onto something: "kidney"
becomes "kidney bean allergenic extract", "When" becomes a topical ethanol gel.
Left alone that turns query expansion into noise, so candidate words are
filtered against a stoplist before any lookup and only exact concept matches
are accepted.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"\b[A-Za-z][A-Za-z\-]{3,}\b")

# Ordinary English plus the clinical vocabulary that surrounds a drug name in a
# question. Every one of these has an RxNorm concept of some kind; none of them
# is what the asker meant.
STOPLIST = frozenset(
    """about acute adult adults advice after against also among analysis
    associated because been before being below between both cause caused causes
    chronic clinical combination compared condition conditions contraindicated
    control could criteria current daily data disease diseases does dosage dose
    doses dosing drug drugs during effect effects elderly essential evidence
    failure female first following from function given group guideline
    guidelines have healthy high higher history hospital human impact increase
    increased indication indications infection injury interaction interactions
    kidney level levels liver long lower management managing measure moderate
    monitor monitoring more most much need needs normal older other outcome
    outcomes over patient patients pediatric people phase practice pregnancy
    pregnant prevent prevention primary randomized range rate recommend
    recommended reduce reduced renal report research response result results
    review risk risks safe safety score screening secondary series severe
    should side single standard start starting study studies symptom symptoms
    system take taken taking test testing than that their therapy these this
    those through time trial trials treat treated treatment under used using
    versus what when where which while with within without work year years
    young""".split()
)


def candidate_terms(text: str) -> list[str]:
    """Words from ``text`` that might plausibly be a drug name."""
    seen: set[str] = set()
    out: list[str] = []
    for word in _WORD.findall(text or ""):
        low = word.lower()
        if low in STOPLIST or low in seen:
            continue
        seen.add(low)
        out.append(word)
    return out


def drug_concepts(text: str, limit: int = 4) -> list[dict]:
    """Resolve candidate words to RxNorm concepts, exact matches only."""
    from medrag.sources.rxnorm import normalize

    found: list[dict] = []
    for word in candidate_terms(text):
        if len(found) >= limit:
            break
        concept = normalize(word, allow_approximate=False)
        if concept:
            found.append(
                {"term": word, "rxcui": concept.rxcui, "normalized": concept.name}
            )
    return found


def drug_names(text: str, limit: int = 4) -> list[str]:
    """Just the normalised names, for building a label query."""
    return [c["normalized"] for c in drug_concepts(text, limit)]
