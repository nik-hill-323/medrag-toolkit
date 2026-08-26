import pathlib

import pytest

from medrag.sources.base import Document

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def pubmed_xml() -> str:
    return (FIXTURES / "pubmed_efetch.xml").read_text()


@pytest.fixture(scope="session")
def openfda_payload() -> dict:
    import json

    return json.loads((FIXTURES / "openfda_label.json").read_text())


@pytest.fixture
def corpus() -> list[Document]:
    """A tiny offline corpus with one clear answer and two distractors."""
    return [
        Document(
            id="pubmed:1",
            source="pubmed",
            title="Metformin in chronic kidney disease",
            text=(
                "Metformin is contraindicated when eGFR is below 30 mL/min per 1.73 m2. "
                "The dose should be reviewed when eGFR falls between 30 and 45. "
                "Lactic acidosis remains rare in this population."
            ),
            url="https://pubmed.ncbi.nlm.nih.gov/1/",
            metadata={"journal": "Journal", "year": "2020"},
        ),
        Document(
            id="pubmed:2",
            source="pubmed",
            title="Lisinopril and renal function",
            text=(
                "Lisinopril is an ACE inhibitor used in hypertension. "
                "Potassium and creatinine should be monitored after initiation."
            ),
        ),
        Document(
            id="openfda:3",
            source="openfda",
            title="Ibuprofen label, warnings",
            text=(
                "Ibuprofen may cause gastrointestinal bleeding. "
                "Use the lowest effective dose for the shortest duration."
            ),
        ),
    ]
