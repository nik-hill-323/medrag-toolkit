"""PubMed via NCBI E-utilities.

esearch returns PMIDs for a query, efetch returns the records. Abstracts are
what we index; papers without one are skipped, since there is nothing to quote.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

from medrag.config import CONTACT_EMAIL, CONTACT_TOOL, NCBI_API_KEY
from medrag.sources.base import Document
from medrag.sources.http import get_json, get_text

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def _identity() -> dict:
    params = {"tool": CONTACT_TOOL}
    if CONTACT_EMAIL:
        params["email"] = CONTACT_EMAIL
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    return params


def _abstract_text(article: ET.Element) -> str:
    """Join the labelled sections of a structured abstract into one string."""
    parts = []
    for node in article.iter("AbstractText"):
        label = node.get("Label")
        body = "".join(node.itertext()).strip()
        if not body:
            continue
        parts.append(f"{label}: {body}" if label else body)
    return " ".join(parts).strip()


def parse_efetch(xml_text: str) -> list[Document]:
    """Turn an efetch XML payload into documents. Split out so it is testable."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    docs: list[Document] = []
    for article in root.iter("PubmedArticle"):
        pmid_node = article.find(".//PMID")
        pmid = (pmid_node.text or "").strip() if pmid_node is not None else ""
        if not pmid:
            continue

        abstract = _abstract_text(article)
        if not abstract:
            continue  # nothing quotable

        title_node = article.find(".//ArticleTitle")
        title = "".join(title_node.itertext()).strip() if title_node is not None else pmid

        journal_node = article.find(".//Journal/Title")
        year_node = article.find(".//JournalIssue/PubDate/Year")

        docs.append(
            Document(
                id=f"pubmed:{pmid}",
                source="pubmed",
                title=title,
                text=abstract,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                metadata={
                    "pmid": pmid,
                    "journal": journal_node.text if journal_node is not None else None,
                    "year": year_node.text if year_node is not None else None,
                },
            )
        )
    return docs


class PubMedSource:
    """Peer-reviewed literature. The evidence base for clinical questions."""

    name = "pubmed"

    def search(self, query: str, limit: int = 10) -> list[Document]:
        found = get_json(
            ESEARCH,
            {
                **_identity(),
                "db": "pubmed",
                "term": query,
                "retmax": str(limit),
                "retmode": "json",
                "sort": "relevance",
            },
        )
        ids = found.get("esearchresult", {}).get("idlist", [])
        if not ids:
            return []

        xml_text = get_text(
            EFETCH,
            {**_identity(), "db": "pubmed", "id": ",".join(ids), "retmode": "xml"},
        )
        return parse_efetch(xml_text)
