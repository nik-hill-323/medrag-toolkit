"""Command line interface.

    medrag ask "When is metformin contraindicated in CKD?"
    medrag ask "..." --json --backend ollama --model llama3.1
    medrag sources "metformin"
"""

from __future__ import annotations

import argparse
import json
import sys

from medrag.pipeline import MedRAG
from medrag.sources.openfda import OpenFDASource
from medrag.sources.pubmed import PubMedSource


def _build(names: list[str]) -> list:
    available = {"pubmed": PubMedSource, "openfda": OpenFDASource}
    unknown = [n for n in names if n not in available]
    if unknown:
        raise SystemExit(f"unknown source(s): {', '.join(unknown)}; pick from {list(available)}")
    return [available[n]() for n in names]


def cmd_ask(args: argparse.Namespace) -> int:
    rag = MedRAG(sources=_build(args.sources), normalize_drugs=not args.no_normalize)
    answer = rag.ask(
        args.question, per_source=args.per_source, backend=args.backend, model=args.model
    )
    report = rag.last_report

    if args.json:
        payload = answer.to_dict()
        payload["report"] = {
            "documents_fetched": report.documents_fetched,
            "chunks_indexed": report.chunks_indexed,
            "sources_used": report.sources_used,
            "sources_failed": report.sources_failed,
            "normalized_drugs": report.normalized_drugs,
        }
        json.dump(payload, sys.stdout, indent=2)
        print()
        return 0

    print(f"\n{answer.text}\n")

    if answer.claims:
        print("Sources")
        for source in answer.sources():
            print(f"  [{source['citation']}] {source['reference']}")
            if source["url"]:
                print(f"       {source['url']}")

    if answer.rejected:
        print("\nDropped as ungrounded")
        for claim in answer.rejected:
            print(f"  - {claim.text[:96]}")
            print(f"    {claim.grounding.reason}")

    print(
        f"\n{report.documents_fetched} documents, {report.chunks_indexed} chunks, "
        f"sources: {', '.join(report.sources_used) or 'none'}"
        + (f" (failed: {', '.join(report.sources_failed)})" if report.sources_failed else "")
    )
    print(f"groundedness {answer.groundedness:.2f}")
    return 0


def cmd_sources(args: argparse.Namespace) -> int:
    for source in _build(args.sources):
        try:
            docs = source.search(args.query, limit=args.limit)
        except Exception as exc:
            print(f"{source.name}: unavailable ({exc})")
            continue
        print(f"{source.name}: {len(docs)} documents")
        for doc in docs:
            print(f"  {doc.id}")
            print(f"    {doc.title[:88]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="medrag", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="answer a question with citations")
    ask.add_argument("question")
    ask.add_argument("--sources", nargs="+", default=["pubmed", "openfda"])
    ask.add_argument("--per-source", type=int, default=6)
    ask.add_argument("--backend", default="extractive", choices=("extractive", "ollama", "openai"))
    ask.add_argument("--model", default="llama3.1")
    ask.add_argument("--json", action="store_true")
    ask.add_argument("--no-normalize", action="store_true", help="skip RxNorm drug lookup")
    ask.set_defaults(func=cmd_ask)

    src = sub.add_parser("sources", help="show what each source returns for a query")
    src.add_argument("query")
    src.add_argument("--sources", nargs="+", default=["pubmed", "openfda"])
    src.add_argument("--limit", type=int, default=5)
    src.set_defaults(func=cmd_sources)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
