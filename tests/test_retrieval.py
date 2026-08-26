from medrag.retrieval.chunk import chunk_all, chunk_document, split_sentences
from medrag.retrieval.dense import DenseIndex, HashedNGramEmbedder
from medrag.retrieval.hybrid import HybridRetriever
from medrag.retrieval.sparse import BM25, tokenize
from medrag.sources.base import Document


def test_sentence_split_survives_abbreviations_and_decimals():
    text = "Give 0.5 mg daily. See Fig. 2 for details. Risk is approx. 5 per 1,000."
    assert len(split_sentences(text)) == 3


def test_chunks_are_whole_sentences():
    text = " ".join(f"Sentence {i} here." for i in range(20))
    doc = Document(id="d", source="s", title="t", text=text)
    for chunk in chunk_document(doc, max_tokens=12, overlap=4):
        assert chunk.text == " ".join(chunk.sentences)
        assert all(s.endswith(".") for s in chunk.sentences)


def test_chunking_covers_every_sentence():
    text = " ".join(f"Fact number {i}." for i in range(15))
    doc = Document(id="d", source="s", title="t", text=text)
    covered = {s for c in chunk_document(doc, max_tokens=10, overlap=3) for s in c.sentences}
    assert covered == set(split_sentences(doc.text))


def test_chunking_terminates_when_one_sentence_exceeds_the_window():
    doc = Document(id="d", source="s", title="t", text=" ".join(["word"] * 300) + ".")
    chunks = chunk_document(doc, max_tokens=10, overlap=4)
    assert len(chunks) == 1


def test_bm25_prefers_the_document_containing_the_query_terms(corpus):
    chunks = chunk_all(corpus)
    hits = BM25(chunks).search("metformin eGFR contraindicated", limit=3)
    assert hits
    assert chunks[hits[0][0]].doc_id == "pubmed:1"


def test_bm25_stopwords_do_not_dominate():
    assert "the" not in tokenize("the metformin of the kidney")


def test_dense_matches_across_word_forms(corpus):
    """Character n-grams are what let a query form match a document form."""
    chunks = chunk_all(corpus)
    hits = DenseIndex(chunks).search("monitoring creatinine", limit=3)
    assert hits
    assert chunks[hits[0][0]].doc_id == "pubmed:2"


def test_embeddings_are_deterministic_and_normalised():
    emb = HashedNGramEmbedder(dim=128)
    a = emb.encode(["metformin dosing"])
    b = emb.encode(["metformin dosing"])
    assert (a == b).all()
    assert abs(float((a[0] ** 2).sum()) - 1.0) < 1e-5


def test_empty_corpus_returns_no_hits():
    assert HybridRetriever([]).search("anything") == []


def test_hybrid_reports_which_retriever_found_each_hit(corpus):
    hits = HybridRetriever(corpus).search("metformin contraindicated eGFR", limit=3)
    assert hits
    assert hits[0].chunk.doc_id == "pubmed:1"
    assert all(h.found_by in {"dense", "sparse", "both"} for h in hits)


def test_hybrid_ranks_above_either_retriever_alone(corpus):
    """The point of fusion: agreement between the two should win."""
    hits = HybridRetriever(corpus).search("metformin eGFR below 30", limit=3)
    assert hits[0].found_by == "both"


def test_benchmark_corpus_fixture_is_usable():
    """The benchmark is quoted in the README, so its corpus must stay loadable."""
    import json
    import pathlib

    from medrag.sources.base import Document

    path = pathlib.Path(__file__).parent / "fixtures" / "benchmark_corpus.json"
    docs = [Document(**d) for d in json.loads(path.read_text())]
    assert len(docs) >= 50
    assert all(d.text.strip() for d in docs)
    assert len({d.id for d in docs}) == len(docs)
