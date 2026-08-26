"""Known-item retrieval benchmark.

Every query is built from a sentence that appears in exactly one document, with
a few content words dropped to stop it being a verbatim string match. The
correct answer is therefore known, and the question is simply whether each
retriever puts that document in its top k.

The corpus is the real PubMed payload captured in tests/fixtures, so this runs
offline and reproduces exactly. Nothing here is a claim about clinical
accuracy: it measures retrieval, and only retrieval.

    python scripts/benchmark_retrieval.py
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random

from medrag.retrieval.chunk import chunk_all, split_sentences
from medrag.retrieval.dense import DenseIndex
from medrag.retrieval.hybrid import HybridRetriever
from medrag.retrieval.sparse import BM25
from medrag.sources.base import Document

FIXTURE = (
    pathlib.Path(__file__).resolve().parents[1]
    / "tests"
    / "fixtures"
    / "benchmark_corpus.json"
)


def load_corpus() -> list[Document]:
    raw = json.loads(FIXTURE.read_text())
    return [Document(**d) for d in raw]
_STOP = {"the", "a", "an", "of", "and", "in", "to", "for", "with", "is", "are", "was", "were"}

# Crude morphological edits, standing in for a user who does not happen to type
# the document's exact word forms. BM25 sees a different token; character
# n-grams still overlap.
_MUTATIONS = (
    ("ies", "y"),
    ("s", ""),
    ("ing", "e"),
    ("ed", ""),
    ("tion", "ting"),
    ("al", ""),
)


def mutate(word: str, rng: random.Random) -> str:
    if len(word) < 6:
        return word
    for suffix, replacement in _MUTATIONS:
        if word.lower().endswith(suffix):
            return word[: -len(suffix)] + replacement
    # otherwise clip the tail, which is what a stemmer would do anyway
    return word[:-2] if rng.random() < 0.5 else word


def build_queries(
    docs, per_doc: int, drop: float, seed: int, paraphrase: bool = False
) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    queries: list[tuple[str, str]] = []
    for doc in docs:
        sentences = [s for s in split_sentences(doc.text) if len(s.split()) >= 10]
        rng.shuffle(sentences)
        for sentence in sentences[:per_doc]:
            words = [w for w in sentence.split() if w.lower() not in _STOP]
            keep = [w for w in words if rng.random() > drop]
            if paraphrase:
                keep = [mutate(w, rng) for w in keep]
            if len(keep) >= 4:
                queries.append((" ".join(keep), doc.id))
    return queries


def recall_at_k(ranked_doc_ids: list[str], gold: str, k: int) -> float:
    return 1.0 if gold in ranked_doc_ids[:k] else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--per-doc", type=int, default=3)
    ap.add_argument("--drop", type=float, default=0.4, help="fraction of content words removed")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument(
        "--paraphrase",
        action="store_true",
        help="mutate word endings, so exact lexical match no longer works",
    )
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    docs = load_corpus()
    chunks = chunk_all(docs)
    queries = build_queries(docs, args.per_doc, args.drop, args.seed, args.paraphrase)

    bm25 = BM25(chunks)
    dense = DenseIndex(chunks)
    hybrid = HybridRetriever(docs)

    top = max(args.k)
    totals = {name: dict.fromkeys(args.k, 0.0) for name in ("sparse", "dense", "hybrid")}

    for query, gold in queries:
        ranked = {
            "sparse": [chunks[i].doc_id for i, _ in bm25.search(query, top * 3)],
            "dense": [chunks[i].doc_id for i, _ in dense.search(query, top * 3)],
            "hybrid": [h.chunk.doc_id for h in hybrid.search(query, top * 3)],
        }
        for name, ids in ranked.items():
            # collapse chunk hits to first occurrence of each document
            seen: list[str] = []
            for doc_id in ids:
                if doc_id not in seen:
                    seen.append(doc_id)
            for k in args.k:
                totals[name][k] += recall_at_k(seen, gold, k)

    n = len(queries)
    report = {
        "documents": len(docs),
        "chunks": len(chunks),
        "queries": n,
        "content_words_dropped": args.drop,
        "paraphrased": args.paraphrase,
        "recall": {
            name: {f"@{k}": round(v / n, 4) for k, v in ks.items()} for name, ks in totals.items()
        },
    }

    print(f"corpus {len(docs)} documents, {len(chunks)} chunks")
    mode = ", word endings mutated" if args.paraphrase else ""
    print(f"{n} known-item queries, {int(args.drop * 100)}% of content words dropped{mode}\n")
    header = "".join(f"recall@{k:<5}" for k in args.k)
    print(f"{'':<9}{header}")
    for name in ("sparse", "dense", "hybrid"):
        row = "".join(f"{totals[name][k] / n:<13.3f}" for k in args.k)
        print(f"{name:<9}{row}")

    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
