"""Chunking.

Chunks are built out of whole sentences. That matters downstream: the answer
quotes sentences and cites the chunk they came from, so a chunk that ends
mid-sentence produces a citation that does not read as a claim.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from medrag.sources.base import Document

# Split on sentence punctuation, but not on the abbreviations and decimals that
# fill clinical text: "e.g.", "vs.", "0.5 mg", "Fig. 2".
_ABBREV = r"(?<!\b[A-Z])(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bFig)(?<!\bNo)(?<!\bDr)(?<!\bApprox)"
_SENTENCE = re.compile(rf"{_ABBREV}(?<=[.!?])\s+(?=[A-Z(\[])")
_WORD = re.compile(r"\w+")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


@dataclass(frozen=True)
class Chunk:
    """A retrievable window of a document, tied back to its source."""

    id: str
    doc_id: str
    text: str
    sentences: tuple[str, ...]
    document: Document

    @property
    def token_count(self) -> int:
        return len(_WORD.findall(self.text))


def chunk_document(doc: Document, max_tokens: int = 120, overlap: int = 24) -> list[Chunk]:
    """Pack sentences into windows of at most ``max_tokens``, overlapping."""
    sentences = split_sentences(doc.text)
    if not sentences:
        return []

    lengths = [len(_WORD.findall(s)) for s in sentences]
    chunks: list[Chunk] = []
    start = 0

    while start < len(sentences):
        total = 0
        end = start
        while end < len(sentences) and (total + lengths[end] <= max_tokens or end == start):
            total += lengths[end]
            end += 1

        window = tuple(sentences[start:end])
        chunks.append(
            Chunk(
                id=f"{doc.id}#{len(chunks)}",
                doc_id=doc.id,
                text=" ".join(window),
                sentences=window,
                document=doc,
            )
        )

        if end >= len(sentences):
            break

        # Step back far enough to carry ``overlap`` tokens into the next window.
        back = 0
        step = end
        while step - 1 > start and back + lengths[step - 1] <= overlap:
            step -= 1
            back += lengths[step]
        start = step if step > start else end

    return chunks


def chunk_all(docs: list[Document], max_tokens: int = 120, overlap: int = 24) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc, max_tokens, overlap))
    return out
