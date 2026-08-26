"""Request and response models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    sources: list[str] = Field(default_factory=lambda: ["pubmed", "openfda"])
    per_source: int = Field(6, ge=1, le=20)
    backend: str = Field("extractive", pattern="^(extractive|ollama|openai)$")
    model: str = "llama3.1"


class SourceRef(BaseModel):
    citation: int
    id: str
    source: str
    title: str
    url: str
    reference: str
    found_by: str


class ClaimOut(BaseModel):
    text: str
    citation: int
    chunk_id: str
    doc_id: str
    grounded: bool
    groundedness: float
    reason: str


class AskResponse(BaseModel):
    question: str
    answer: str
    backend: str
    abstained: bool
    groundedness: float
    claims: list[ClaimOut]
    rejected: list[ClaimOut]
    sources: list[SourceRef]
    documents_fetched: int
    chunks_indexed: int
    sources_used: list[str]
    sources_failed: list[str]
    latency_ms: float
