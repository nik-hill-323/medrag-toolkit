"""RxNorm drug-name normalisation.

Free text says "Glucophage", "metformin HCl", or a misspelling. RxNorm maps all
of those onto one concept, which is what makes a label lookup land. Used to
expand a query before retrieval rather than as a source of prose.
"""

from __future__ import annotations

from dataclasses import dataclass

from medrag.sources.http import SourceUnavailable, get_json

BASE = "https://rxnav.nlm.nih.gov/REST"


@dataclass(frozen=True)
class DrugConcept:
    rxcui: str
    name: str
    source_term: str


def normalize(term: str, *, allow_approximate: bool = True) -> DrugConcept | None:
    """Map a drug mention onto an RxNorm concept, or None if it is not a drug.

    ``allow_approximate`` turns on RxNav's fuzzy matcher, which fixes
    misspellings but will also match ordinary English words onto unrelated
    products. Callers scanning free text should leave it off.
    """
    term = term.strip()
    if not term:
        return None

    try:
        exact = get_json(f"{BASE}/rxcui.json", {"name": term}, min_interval=0.15)
        ids = exact.get("idGroup", {}).get("rxnormId") or []
        if ids:
            name = _concept_name(ids[0]) or term
            return DrugConcept(rxcui=ids[0], name=name, source_term=term)

        if not allow_approximate:
            return None

        # Fall back to approximate matching, which handles misspellings.
        approx = get_json(
            f"{BASE}/approximateTerm.json", {"term": term, "maxEntries": "1"}, min_interval=0.15
        )
        candidates = approx.get("approximateGroup", {}).get("candidate") or []
        if candidates:
            rxcui = candidates[0].get("rxcui", "")
            if rxcui:
                return DrugConcept(
                    rxcui=rxcui, name=_concept_name(rxcui) or term, source_term=term
                )
    except SourceUnavailable:
        return None

    return None


def _concept_name(rxcui: str) -> str | None:
    try:
        data = get_json(f"{BASE}/rxcui/{rxcui}/property.json", {"propName": "RxNorm Name"},
                        min_interval=0.15)
    except SourceUnavailable:
        return None
    props = data.get("propConceptGroup", {}).get("propConcept") or []
    return props[0].get("propValue") if props else None
