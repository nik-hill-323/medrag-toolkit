"""Hybrid retrieval by reciprocal rank fusion.

Dense and BM25 scores are on different scales, so they cannot be added.
RRF sidesteps that by combining ranks instead of scores: each retriever
contributes 1/(k + rank), which needs no calibration and no tuning per query.
"""

from __future__ import annotations

from dataclasses import dataclass

from medrag.config import RetrievalConfig
from medrag.retrieval.chunk import Chunk, chunk_all
from medrag.retrieval.dense import DenseIndex
from medrag.retrieval.sparse import BM25
from medrag.sources.base import Document


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_rank: int | None
    sparse_rank: int | None

    @property
    def found_by(self) -> str:
        if self.dense_rank is not None and self.sparse_rank is not None:
            return "both"
        return "dense" if self.dense_rank is not None else "sparse"


class HybridRetriever:
    """Builds both indexes over the same chunks and fuses their rankings."""

    def __init__(self, documents: list[Document], config: RetrievalConfig | None = None) -> None:
        self.config = config or RetrievalConfig()
        self.chunks: list[Chunk] = chunk_all(
            documents, self.config.chunk_tokens, self.config.chunk_overlap
        )
        self.bm25 = BM25(self.chunks)
        self.dense = DenseIndex(self.chunks, dim=self.config.dense_dim)

    def search(self, query: str, limit: int | None = None) -> list[Hit]:
        limit = limit or self.config.top_k_final
        k = self.config.rrf_k

        dense_hits = self.dense.search(query, self.config.top_k_dense)
        sparse_hits = self.bm25.search(query, self.config.top_k_sparse)

        fused: dict[int, float] = {}
        dense_rank: dict[int, int] = {}
        sparse_rank: dict[int, int] = {}

        for rank, (idx, _) in enumerate(dense_hits):
            dense_rank[idx] = rank
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
        for rank, (idx, _) in enumerate(sparse_hits):
            sparse_rank[idx] = rank
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)

        order = sorted(fused.items(), key=lambda p: p[1], reverse=True)[:limit]
        return [
            Hit(
                chunk=self.chunks[i],
                score=s,
                dense_rank=dense_rank.get(i),
                sparse_rank=sparse_rank.get(i),
            )
            for i, s in order
        ]
