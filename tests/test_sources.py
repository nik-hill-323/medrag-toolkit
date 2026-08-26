"""Parsers run against real payloads captured from the live APIs.

No test in this suite makes a network call. The fixtures are genuine responses,
so the parsers are exercised on the shapes they will actually see, and CI stays
green when NCBI is slow.
"""

from medrag.sources.openfda import clean_label_text, parse_labels
from medrag.sources.pubmed import parse_efetch
from medrag.sources.terms import candidate_terms


def test_pubmed_parses_real_efetch(pubmed_xml):
    docs = parse_efetch(pubmed_xml)
    assert docs, "fixture should contain at least one article with an abstract"
    for d in docs:
        assert d.id.startswith("pubmed:")
        assert d.source == "pubmed"
        assert d.text.strip()
        assert d.url.startswith("https://pubmed.ncbi.nlm.nih.gov/")


def test_pubmed_skips_articles_without_an_abstract():
    xml = """<PubmedArticleSet><PubmedArticle><MedlineCitation>
      <PMID>999</PMID><Article><ArticleTitle>No abstract here</ArticleTitle></Article>
    </MedlineCitation></PubmedArticle></PubmedArticleSet>"""
    assert parse_efetch(xml) == []


def test_pubmed_survives_malformed_xml():
    assert parse_efetch("<not-xml") == []


def test_openfda_parses_real_label(openfda_payload):
    docs = parse_labels(openfda_payload)
    assert docs
    assert all(d.source == "openfda" for d in docs)
    # one document per label section, so ids must stay distinct
    assert len({d.id for d in docs}) == len(docs)


def test_label_cleaning_removes_printing_artefacts():
    raw = "4 CONTRAINDICATIONS Tablets are contraindicated [ see Warnings ( 5.1 ) ] in patients."
    cleaned = clean_label_text(raw)
    assert "CONTRAINDICATIONS" not in cleaned
    assert "see Warnings" not in cleaned
    assert "( 5.1 )" not in cleaned
    assert cleaned.startswith("Tablets are contraindicated")


def test_drug_candidates_exclude_ordinary_words():
    """RxNorm matches almost any word, so filtering happens before lookup."""
    terms = candidate_terms("When is metformin contraindicated in chronic kidney disease?")
    assert terms == ["metformin"]


def test_drug_candidates_keep_multiple_drugs():
    assert candidate_terms("Can I take lisinopril with ibuprofen?") == ["lisinopril", "ibuprofen"]
