"""Answer construction.

Two backends, one contract: whatever produces the prose, every sentence is
checked against the passage it cites before it is returned.

``extractive`` is the default. It quotes retrieved sentences directly, so it
cannot hallucinate by construction, needs no key and no model, and gives the
rest of the pipeline something real to be tested against. ``ollama`` and
``openai`` generate instead, and are held to exactly the same gate: a sentence
that fails grounding is moved out of the answer and reported.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass, field

from medrag.answer.ground import Grounding, check, content_tokens
from medrag.config import AnswerConfig
from medrag.retrieval.chunk import split_sentences
from medrag.retrieval.hybrid import Hit

SYSTEM_PROMPT = (
    "You answer medical questions using only the numbered passages provided. "
    "Cite the passage number in square brackets after every sentence, like [2]. "
    "If the passages do not answer the question, say so. Never state a number "
    "that does not appear in the passages."
)


@dataclass
class Claim:
    """One sentence of the answer, with the passage it was drawn from."""

    text: str
    citation_index: int
    chunk_id: str
    doc_id: str
    grounding: Grounding

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "citation": self.citation_index,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "grounded": self.grounding.supported,
            "groundedness": self.grounding.score,
            "reason": self.grounding.reason,
        }


@dataclass
class Answer:
    question: str
    claims: list[Claim]
    rejected: list[Claim]
    hits: list[Hit]
    backend: str
    abstained: bool = False
    note: str = ""
    _sources: list[dict] = field(default_factory=list)

    @property
    def text(self) -> str:
        if self.abstained:
            return self.note
        return " ".join(f"{c.text} [{c.citation_index}]" for c in self.claims)

    @property
    def groundedness(self) -> float:
        """Share of returned sentences that passed the grounding check."""
        total = len(self.claims) + len(self.rejected)
        return round(len(self.claims) / total, 4) if total else 0.0

    def sources(self) -> list[dict]:
        seen: dict[str, dict] = {}
        for i, hit in enumerate(self.hits, start=1):
            doc = hit.chunk.document
            if doc.id in seen:
                continue
            seen[doc.id] = {
                "citation": i,
                "id": doc.id,
                "source": doc.source,
                "title": doc.title,
                "url": doc.url,
                "reference": doc.citation(),
                "found_by": hit.found_by,
            }
        return list(seen.values())

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.text,
            "backend": self.backend,
            "abstained": self.abstained,
            "groundedness": self.groundedness,
            "claims": [c.to_dict() for c in self.claims],
            "rejected": [c.to_dict() for c in self.rejected],
            "sources": self.sources(),
        }


# --------------------------------------------------------------------- backends


def _rank_sentences(question: str, hits: list[Hit]) -> list[tuple[float, str, int, Hit]]:
    """Score every retrieved sentence by overlap with the question."""
    q = content_tokens(question)
    scored: list[tuple[float, str, int, Hit]] = []
    for i, hit in enumerate(hits, start=1):
        for sentence in hit.chunk.sentences:
            tokens = content_tokens(sentence)
            if not tokens:
                continue
            overlap = len(q & tokens) / max(len(q), 1)
            # Nudge toward the better-ranked passages when overlap ties.
            scored.append((overlap + hit.score, sentence, i, hit))
    scored.sort(key=lambda t: t[0], reverse=True)
    return scored


def _too_similar(tokens: set[str], seen: list[set[str]], threshold: float = 0.8) -> bool:
    """Jaccard overlap against sentences already chosen.

    Different manufacturers file near-identical label text, so exact-match
    deduplication leaves an answer repeating the same contraindication three
    times with three different citations.
    """
    for prior in seen:
        union = tokens | prior
        if union and len(tokens & prior) / len(union) >= threshold:
            return True
    return False


def extractive_answer(question: str, hits: list[Hit], cfg: AnswerConfig) -> list[Claim]:
    """Quote the retrieved sentences that best answer the question."""
    claims: list[Claim] = []
    seen: list[set[str]] = []

    for _, sentence, index, hit in _rank_sentences(question, hits):
        if len(claims) >= cfg.max_sentences:
            break
        tokens = content_tokens(sentence)
        if not tokens or _too_similar(tokens, seen):
            continue
        seen.append(tokens)
        claims.append(
            Claim(
                text=sentence,
                citation_index=index,
                chunk_id=hit.chunk.id,
                doc_id=hit.chunk.doc_id,
                grounding=check(sentence, hit.chunk.text, cfg.groundedness_threshold),
            )
        )
    return claims


def _build_prompt(question: str, hits: list[Hit]) -> str:
    passages = "\n\n".join(
        f"[{i}] {hit.chunk.text}" for i, hit in enumerate(hits, start=1)
    )
    return f"{SYSTEM_PROMPT}\n\nPassages:\n{passages}\n\nQuestion: {question}\nAnswer:"


def _call_ollama(prompt: str, model: str) -> str:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    body = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
    req = urllib.request.Request(
        f"{host}/api/generate", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode()).get("response", "")


def _call_openai(prompt: str, model: str) -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    body = json.dumps(
        {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0}
    ).encode()
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read().decode())
    return payload["choices"][0]["message"]["content"]


_CITE = __import__("re").compile(r"\[(\d+)\]")


def generated_answer(
    question: str, hits: list[Hit], cfg: AnswerConfig, backend: str, model: str
) -> list[Claim]:
    """Generate with an LLM, then bind each sentence to the passage it cited."""
    prompt = _build_prompt(question, hits)
    raw = _call_ollama(prompt, model) if backend == "ollama" else _call_openai(prompt, model)

    claims: list[Claim] = []
    for sentence in split_sentences(raw):
        found = _CITE.findall(sentence)
        clean = _CITE.sub("", sentence).strip()
        if not clean:
            continue

        if found:
            index = int(found[0])
            hit = hits[index - 1] if 1 <= index <= len(hits) else None
        else:
            index, hit = 0, None

        if hit is None:
            # An uncited sentence has nothing to be checked against, so it is
            # rejected outright rather than shown without provenance.
            claims.append(
                Claim(
                    text=clean,
                    citation_index=index,
                    chunk_id="",
                    doc_id="",
                    grounding=Grounding(0.0, False, (), (), False),
                )
            )
            continue

        claims.append(
            Claim(
                text=clean,
                citation_index=index,
                chunk_id=hit.chunk.id,
                doc_id=hit.chunk.doc_id,
                grounding=check(clean, hit.chunk.text, cfg.groundedness_threshold),
            )
        )
    return claims[: cfg.max_sentences]
