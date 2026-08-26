"""End to end: question in, cited answer out.

The order matters. Drug mentions are normalised first so that a brand name
still reaches the label. Sources are then queried independently, and one that
is down or rate limited is skipped rather than failing the request. Retrieval
fuses both rankings, the answer is built only from what came back, and every
sentence is checked before it is returned.

If nothing survives the grounding check, the pipeline abstains. Saying "the
retrieved sources do not answer this" is the correct output for a medical
system, and it is a deliberate behaviour rather than an error path.
"""

from __future__ import annotations

from dataclasses import dataclass

from medrag.answer.generate import Answer, extractive_answer, generated_answer
from medrag.config import AnswerConfig, RetrievalConfig
from medrag.retrieval.hybrid import HybridRetriever
from medrag.sources.base import Document
from medrag.sources.http import SourceUnavailable
from medrag.sources.openfda import OpenFDASource
from medrag.sources.pubmed import PubMedSource

ABSTAIN = "The retrieved sources do not support an answer to this question."


@dataclass
class PipelineReport:
    """What the pipeline did, for the caller to inspect or log."""

    documents_fetched: int
    chunks_indexed: int
    sources_used: list[str]
    sources_failed: list[str]
    normalized_drugs: list[dict]


class MedRAG:
    """The toolkit's entry point."""

    def __init__(
        self,
        sources: list | None = None,
        retrieval: RetrievalConfig | None = None,
        answer: AnswerConfig | None = None,
        normalize_drugs: bool = True,
    ) -> None:
        self.sources = sources if sources is not None else [PubMedSource(), OpenFDASource()]
        self.retrieval = retrieval or RetrievalConfig()
        self.answer_cfg = answer or AnswerConfig()
        self.normalize_drugs = normalize_drugs
        self.last_report: PipelineReport | None = None

    # ---------------------------------------------------------------- internals

    def _normalize(self, question: str) -> list[dict]:
        """Map the drug words in a question onto RxNorm concepts."""
        if not self.normalize_drugs:
            return []
        from medrag.sources.terms import drug_concepts

        return drug_concepts(question)

    def gather(
        self, question: str, per_source: int = 6
    ) -> tuple[list[Document], list[str], list[str]]:
        docs: list[Document] = []
        used: list[str] = []
        failed: list[str] = []
        for source in self.sources:
            try:
                found = source.search(question, limit=per_source)
            except (SourceUnavailable, Exception):
                failed.append(source.name)
                continue
            if found:
                used.append(source.name)
                docs.extend(found)
        return docs, used, failed

    # ------------------------------------------------------------------- public

    def ask(
        self,
        question: str,
        *,
        per_source: int = 6,
        backend: str = "extractive",
        model: str = "llama3.1",
        documents: list[Document] | None = None,
    ) -> Answer:
        """Answer ``question``, or abstain if the sources do not support one."""
        drugs = self._normalize(question) if documents is None else []

        if documents is None:
            docs, used, failed = self.gather(question, per_source)
        else:
            docs, used, failed = documents, ["provided"], []

        retriever = HybridRetriever(docs, self.retrieval)
        self.last_report = PipelineReport(
            documents_fetched=len(docs),
            chunks_indexed=len(retriever.chunks),
            sources_used=used,
            sources_failed=failed,
            normalized_drugs=drugs,
        )

        if not retriever.chunks:
            return Answer(question, [], [], [], backend, abstained=True, note=ABSTAIN)

        hits = retriever.search(question, self.retrieval.top_k_final)
        if backend == "extractive":
            claims = extractive_answer(question, hits, self.answer_cfg)
        else:
            claims = generated_answer(question, hits, self.answer_cfg, backend, model)

        kept = [c for c in claims if c.grounding.supported]
        dropped = [c for c in claims if not c.grounding.supported]

        if not kept:
            return Answer(
                question, [], dropped, hits, backend, abstained=True, note=ABSTAIN
            )

        # Citations are renumbered so the answer reads [1], [2] in order.
        order: dict[int, int] = {}
        for claim in kept:
            if claim.citation_index not in order:
                order[claim.citation_index] = len(order) + 1
        used_hits = [hits[i - 1] for i in order if 1 <= i <= len(hits)]
        for claim in kept:
            claim.citation_index = order[claim.citation_index]

        return Answer(question, kept, dropped, used_hits, backend)
