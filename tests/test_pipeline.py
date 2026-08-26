from medrag.pipeline import ABSTAIN, MedRAG
from medrag.sources.base import Document


class FlakySource:
    """Stands in for an API that is down or rate limiting."""

    name = "flaky"

    def search(self, query, limit=10):
        raise RuntimeError("upstream is down")


class StubSource:
    name = "stub"

    def __init__(self, docs):
        self.docs = docs

    def search(self, query, limit=10):
        return self.docs[:limit]


def test_answers_from_provided_documents(corpus):
    rag = MedRAG(sources=[], normalize_drugs=False)
    answer = rag.ask("When is metformin contraindicated?", documents=corpus)
    assert not answer.abstained
    assert "[1]" in answer.text
    assert answer.groundedness == 1.0


def test_abstains_when_nothing_is_retrieved():
    rag = MedRAG(sources=[], normalize_drugs=False)
    answer = rag.ask("anything at all", documents=[])
    assert answer.abstained
    assert answer.text == ABSTAIN


def test_a_failing_source_is_reported_not_raised(corpus):
    """One dead API must not take the whole query down."""
    rag = MedRAG(sources=[FlakySource(), StubSource(corpus)], normalize_drugs=False)
    answer = rag.ask("metformin eGFR")
    assert not answer.abstained
    assert rag.last_report.sources_failed == ["flaky"]
    assert rag.last_report.sources_used == ["stub"]


def test_all_sources_failing_abstains():
    rag = MedRAG(sources=[FlakySource()], normalize_drugs=False)
    answer = rag.ask("metformin eGFR")
    assert answer.abstained
    assert rag.last_report.documents_fetched == 0


def test_citations_are_renumbered_from_one(corpus):
    rag = MedRAG(sources=[], normalize_drugs=False)
    answer = rag.ask("metformin eGFR contraindicated", documents=corpus)
    indices = sorted({c.citation_index for c in answer.claims})
    assert indices == list(range(1, len(indices) + 1))


def test_every_citation_resolves_to_a_listed_source(corpus):
    rag = MedRAG(sources=[], normalize_drugs=False)
    answer = rag.ask("metformin eGFR contraindicated", documents=corpus)
    listed = {s["citation"] for s in answer.sources()}
    assert {c.citation_index for c in answer.claims} <= listed


def test_report_counts_are_consistent(corpus):
    rag = MedRAG(sources=[StubSource(corpus)], normalize_drugs=False)
    rag.ask("metformin")
    report = rag.last_report
    assert report.documents_fetched == len(corpus)
    assert report.chunks_indexed >= report.documents_fetched


def test_serialised_answer_is_json_safe(corpus):
    import json

    rag = MedRAG(sources=[], normalize_drugs=False)
    answer = rag.ask("metformin eGFR", documents=corpus)
    payload = json.loads(json.dumps(answer.to_dict()))
    assert payload["question"] == "metformin eGFR"
    assert payload["sources"]


def test_documents_without_text_are_skipped():
    rag = MedRAG(sources=[], normalize_drugs=False)
    empty = [Document(id="d", source="s", title="t", text="   ")]
    assert rag.ask("anything", documents=empty).abstained
