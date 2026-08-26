"""Dense retrieval.

The default embedder is a hashed character-n-gram model: n-grams are hashed
into a fixed-width vector and L2 normalised. It is not a neural sentence
encoder and this README does not pretend otherwise. What it buys is morphology,
so "nephropathy" and "nephropathies" land near each other and misspelled drug
names still retrieve, with no model download and fully deterministic output.

Set ``MEDRAG_EMBEDDER=sentence-transformers`` to swap in a real encoder when
the dependency is installed; the interface is identical.
"""

from __future__ import annotations

import hashlib
import os
import re

import numpy as np

from medrag.retrieval.chunk import Chunk

_WORD = re.compile(r"[a-z0-9]+")


class HashedNGramEmbedder:
    """Deterministic embeddings from hashed word and character n-grams."""

    name = "hashed-ngram"

    def __init__(self, dim: int = 512, char_n: tuple[int, ...] = (3, 4)) -> None:
        self.dim = dim
        self.char_n = char_n

    def _features(self, text: str) -> list[str]:
        words = _WORD.findall((text or "").lower())
        feats = list(words)
        for w in words:
            padded = f"^{w}$"
            for n in self.char_n:
                feats.extend(padded[i : i + n] for i in range(max(len(padded) - n + 1, 0)))
        return feats

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        # The sign bit gives the signed hashing trick, which cancels collisions
        # in expectation instead of letting them accumulate.
        return value % self.dim, 1.0 if (value >> 63) & 1 else -1.0

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature in self._features(text):
                idx, sign = self._bucket(feature)
                out[row, idx] += sign
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, norms, out=out, where=norms > 0)
        return out


class SentenceTransformerEmbedder:  # pragma: no cover - optional dependency
    """Wraps sentence-transformers when it is installed."""

    name = "sentence-transformers"

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def default_embedder(dim: int = 512):
    """Honour MEDRAG_EMBEDDER, falling back to the dependency-free default."""
    if os.environ.get("MEDRAG_EMBEDDER") == "sentence-transformers":
        try:
            return SentenceTransformerEmbedder()
        except Exception:
            pass
    return HashedNGramEmbedder(dim=dim)


class DenseIndex:
    """Exact cosine search. Exact because a query fans out to tens of chunks,
    not millions, so an approximate index would add a dependency and a recall
    cliff for no measurable gain."""

    def __init__(self, chunks: list[Chunk], embedder=None, dim: int = 512) -> None:
        self.chunks = chunks
        self.embedder = embedder or default_embedder(dim)
        self.matrix = (
            self.embedder.encode([c.text for c in chunks])
            if chunks
            else np.zeros((0, dim), dtype=np.float32)
        )

    def search(self, query: str, limit: int = 10) -> list[tuple[int, float]]:
        if not len(self.matrix):
            return []
        q = self.embedder.encode([query])[0]
        sims = self.matrix @ q
        order = np.argsort(-sims)[:limit]
        return [(int(i), float(sims[i])) for i in order if sims[i] > 0]
