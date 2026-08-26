"""FastAPI service.

    uvicorn medrag.serve.api:app --reload
"""

from __future__ import annotations

import time

from fastapi import FastAPI, HTTPException

from medrag.pipeline import MedRAG
from medrag.serve.schemas import AskRequest, AskResponse
from medrag.sources.openfda import OpenFDASource
from medrag.sources.pubmed import PubMedSource

SOURCES = {"pubmed": PubMedSource, "openfda": OpenFDASource}

app = FastAPI(
    title="medrag-toolkit",
    version="0.1.0",
    summary=(
        "Retrieval-augmented answering over PubMed, the FDA drug label index, and RxNorm."
    ),
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "sources": list(SOURCES),
        "backends": ["extractive", "ollama", "openai"],
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    unknown = [s for s in req.sources if s not in SOURCES]
    if unknown:
        raise HTTPException(422, f"unknown source(s): {unknown}; pick from {list(SOURCES)}")

    rag = MedRAG(sources=[SOURCES[s]() for s in req.sources])
    started = time.perf_counter()
    answer = rag.ask(
        req.question, per_source=req.per_source, backend=req.backend, model=req.model
    )
    latency_ms = (time.perf_counter() - started) * 1000

    payload = answer.to_dict()
    report = rag.last_report
    return AskResponse(
        **payload,
        documents_fetched=report.documents_fetched,
        chunks_indexed=report.chunks_indexed,
        sources_used=report.sources_used,
        sources_failed=report.sources_failed,
        latency_ms=round(latency_ms, 1),
    )
