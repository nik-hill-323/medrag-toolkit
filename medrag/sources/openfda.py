"""OpenFDA drug labelling.

The label is the regulator-approved text: indications, dosing, warnings,
contraindications. It is the right source for "what does the label say"
questions, where a journal abstract is not authoritative.
"""

from __future__ import annotations

import re

from medrag.sources.base import Document
from medrag.sources.http import get_json

LABEL_ENDPOINT = "https://api.fda.gov/drug/label.json"

# Ordered by how often they answer a clinical question.
SECTIONS = (
    "indications_and_usage",
    "dosage_and_administration",
    "warnings_and_cautions",
    "contraindications",
    "warnings",
    "adverse_reactions",
    "drug_interactions",
)


# Label prose carries printing artefacts: a leading section number and title,
# and inline cross-references to other sections. Both survive into quotes and
# read as gibberish next to an answer, so they are stripped at ingest.
# Each heading word must be at least two characters and fully capitalised, so
# the pattern stops at the first ordinary word instead of eating its initial.
_SECTION_HEADING = re.compile(r"^\s*\d+(?:\.\d+)*\s+(?:[A-Z][A-Z&/,'\-]+\s+)+")
_CROSS_REF = re.compile(r"\[\s*see [^\]]*\]", re.IGNORECASE)
_SPACED_PAREN = re.compile(r"\(\s+|\s+\)")


def clean_label_text(text: str, section: str | None = None) -> str:
    """Strip printing artefacts from a label section.

    When the section name is known, its title is removed by name. That is
    safer than matching any leading run of capitals, which would eat a genuine
    opening acronym such as "ACE inhibitors are ...".
    """
    text = _CROSS_REF.sub("", text or "")

    if section:
        title = re.escape(section.replace("_", " "))
        text = re.sub(rf"^\s*\d*(?:\.\d+)*\s*{title}\s*", "", text, count=1, flags=re.IGNORECASE)

    text = _SECTION_HEADING.sub("", text)
    text = _SPACED_PAREN.sub(lambda m: "(" if "(" in m.group(0) else ")", text)
    return re.sub(r"\s+", " ", text).strip()


def _label_name(record: dict) -> str:
    fda = record.get("openfda", {})
    for key in ("brand_name", "generic_name", "substance_name"):
        values = fda.get(key)
        if values:
            return str(values[0])
    return "drug label"


def parse_labels(payload: dict, limit_sections: int = 4) -> list[Document]:
    """Turn an OpenFDA response into one document per label section."""
    docs: list[Document] = []
    for record in payload.get("results", []):
        name = _label_name(record)
        set_id = record.get("set_id") or record.get("id") or name
        used = 0
        for section in SECTIONS:
            if used >= limit_sections:
                break
            body = record.get(section)
            if not body:
                continue
            text = clean_label_text(" ".join(body), section=section)
            if len(text) < 40:
                continue
            docs.append(
                Document(
                    id=f"openfda:{set_id}:{section}",
                    source="openfda",
                    title=f"{name} label, {section.replace('_', ' ')}",
                    text=text,
                    url=f"https://api.fda.gov/drug/label.json?search=set_id:{set_id}",
                    metadata={"drug": name, "section": section, "set_id": set_id},
                )
            )
            used += 1
    return docs


class OpenFDASource:
    """Approved drug labelling from the FDA.

    The label index is keyed by drug, not by prose, so passing a whole question
    to it returns nothing. Drug names are pulled out of the question first, and
    if there are none the source reports nothing rather than guessing.
    """

    name = "openfda"

    def __init__(self, drug_extractor=None) -> None:
        if drug_extractor is None:
            from medrag.sources.terms import drug_names

            drug_extractor = drug_names
        self._drug_names = drug_extractor

    def search(self, query: str, limit: int = 3) -> list[Document]:
        drugs = self._drug_names(query, limit=2)
        if not drugs:
            return []

        docs: list[Document] = []
        for drug in drugs:
            try:
                payload = get_json(
                    LABEL_ENDPOINT,
                    {"search": f'openfda.generic_name:"{drug}"', "limit": str(limit)},
                    min_interval=0.2,
                )
            except Exception:
                continue
            docs.extend(parse_labels(payload))
        return docs
