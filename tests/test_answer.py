from medrag.answer.generate import extractive_answer
from medrag.answer.ground import check, content_tokens
from medrag.config import AnswerConfig
from medrag.retrieval.hybrid import HybridRetriever

PASSAGE = (
    "Metformin is contraindicated when eGFR is below 30 mL/min per 1.73 m2. "
    "The dose should be reviewed when eGFR falls between 30 and 45."
)


def test_a_faithful_sentence_is_supported():
    assert check("Metformin is contraindicated when eGFR is below 30 mL/min.", PASSAGE).supported


def test_a_wrong_number_is_caught_even_with_high_overlap():
    """The failure mode that matters most in a medical answer."""
    g = check("Metformin is contraindicated when eGFR is below 15 mL/min.", PASSAGE)
    assert not g.supported
    assert "15" in g.unsupported_numbers
    assert g.score > 0.8, "overlap alone would have accepted this"


def test_an_inserted_negation_is_caught():
    g = check("Metformin is not contraindicated when eGFR is below 30 mL/min.", PASSAGE)
    assert not g.supported
    assert g.negation_mismatch


def test_a_negation_elsewhere_in_the_passage_is_not_a_contradiction():
    """A passage may negate something unrelated to the sentence being checked."""
    sentence = "The dose should be reviewed when eGFR falls between 30 and 45."
    assert check(sentence, PASSAGE).supported


def test_an_unrelated_sentence_is_rejected():
    assert not check("Patients should take aspirin daily.", PASSAGE).supported


def test_empty_sentence_scores_zero():
    assert check("", PASSAGE).score == 0.0


def test_content_tokens_drop_function_words():
    assert content_tokens("the dose of the drug") == {"dose", "drug"}


def test_extractive_answers_are_always_grounded(corpus):
    """Extractive quoting cannot hallucinate: every sentence is a quote."""
    hits = HybridRetriever(corpus).search("metformin contraindicated eGFR", limit=4)
    claims = extractive_answer("When is metformin contraindicated?", hits, AnswerConfig())
    assert claims
    assert all(c.grounding.supported for c in claims)
    assert all(c.grounding.score == 1.0 for c in claims)


def test_extractive_answer_respects_the_sentence_budget(corpus):
    hits = HybridRetriever(corpus).search("metformin", limit=6)
    claims = extractive_answer("metformin", hits, AnswerConfig(max_sentences=2))
    assert len(claims) <= 2


def test_near_duplicate_sentences_are_dropped(corpus):
    """Different manufacturers file near-identical label text."""
    from medrag.sources.base import Document

    dup = "Metformin is contraindicated when eGFR is below 30 mL/min per 1.73 m2."
    docs = [
        Document(id=f"openfda:{i}", source="openfda", title=f"Label {i}", text=dup)
        for i in range(3)
    ]
    hits = HybridRetriever(docs).search("metformin contraindicated", limit=5)
    claims = extractive_answer("metformin contraindicated", hits, AnswerConfig())
    assert len(claims) == 1


def test_every_claim_carries_a_resolvable_citation(corpus):
    hits = HybridRetriever(corpus).search("metformin eGFR", limit=4)
    claims = extractive_answer("metformin eGFR", hits, AnswerConfig())
    for claim in claims:
        assert 1 <= claim.citation_index <= len(hits)
        assert claim.chunk_id and claim.doc_id
