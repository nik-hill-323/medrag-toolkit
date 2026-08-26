"""BM25 lexical retrieval.

Clinical queries carry exact tokens that must match: a drug name, an eGFR
threshold, a dose. Dense vectors blur those; BM25 does not, which is why the
hybrid keeps both.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from medrag.retrieval.chunk import Chunk

_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

# Removing these stops "of" and "the" from dominating the scores. Deliberately
# short: clinical text is dense, and aggressive stoplists drop real terms.
STOPWORDS = frozenset(
    """a an and are as at be but by for from has have how in into is it its of on or
    that the their to was were what when where which who why with""".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _WORD.findall((text or "").lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 over a fixed set of chunks."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(c.text) for c in chunks]
        self.lengths = [len(d) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        self.freqs = [Counter(d) for d in self.docs]

        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(set(d))
        n = max(len(self.docs), 1)
        # Standard BM25 idf with the +1 that keeps it non-negative.
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score(self, query: str) -> list[float]:
        terms = tokenize(query)
        scores = [0.0] * len(self.docs)
        if not terms or not self.avg_len:
            return scores

        for i, freq in enumerate(self.freqs):
            length = self.lengths[i]
            total = 0.0
            for t in terms:
                f = freq.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                total += self.idf.get(t, 0.0) * (f * (self.k1 + 1)) / denom
            scores[i] = total
        return scores

    def search(self, query: str, limit: int = 10) -> list[tuple[int, float]]:
        scored = list(enumerate(self.score(query)))
        scored.sort(key=lambda p: p[1], reverse=True)
        return [(i, s) for i, s in scored[:limit] if s > 0]
