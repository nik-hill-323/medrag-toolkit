"""The document type every source returns, and the fetch protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Document:
    """One retrievable unit of medical text.

    Attributes:
        id: stable identifier, prefixed by source, e.g. ``pubmed:29910420``.
        source: which connector produced it.
        title: human-readable title.
        text: the body used for retrieval and quoting.
        url: where a reader can verify it.
        metadata: source-specific extras (journal, year, drug name, ...).
    """

    id: str
    source: str
    title: str
    text: str
    url: str = ""
    metadata: dict = field(default_factory=dict)

    def citation(self) -> str:
        """A short human-readable reference for display next to an answer."""
        year = self.metadata.get("year")
        journal = self.metadata.get("journal")
        bits = [b for b in (self.title, journal, str(year) if year else None) if b]
        return " · ".join(bits) or self.id

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "title": self.title,
            "text": self.text,
            "url": self.url,
            "metadata": self.metadata,
        }


class Source(Protocol):
    """Anything that can turn a query into documents."""

    name: str

    def search(self, query: str, limit: int = 10) -> list[Document]:  # pragma: no cover
        ...
