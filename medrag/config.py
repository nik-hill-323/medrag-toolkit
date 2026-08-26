"""Configuration.

Nothing here needs an API key. PubMed, OpenFDA and RxNorm are all open
endpoints; the only thing they ask for is a polite request rate and a way to
identify the caller, which is what ``CONTACT_TOOL`` and ``CONTACT_EMAIL`` are
for.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# NCBI asks callers to identify themselves. Override with MEDRAG_CONTACT_EMAIL.
CONTACT_TOOL = "medrag-toolkit"
CONTACT_EMAIL = os.environ.get("MEDRAG_CONTACT_EMAIL", "")

# NCBI allows 3 requests/second without an API key, 10 with one.
NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "")


@dataclass(frozen=True)
class RetrievalConfig:
    chunk_tokens: int = 120
    chunk_overlap: int = 24
    dense_dim: int = 512
    top_k_dense: int = 12
    top_k_sparse: int = 12
    top_k_final: int = 6
    # Reciprocal rank fusion constant, from the Cormack et al. paper.
    rrf_k: int = 60


@dataclass(frozen=True)
class AnswerConfig:
    max_sentences: int = 4
    # A sentence needs this much content-word overlap with its cited chunk
    # before it counts as grounded.
    groundedness_threshold: float = 0.55
