"""Shared document model used by every ingestion loader."""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Document:
    document_id: str
    title: str
    content: str
    source: str
    section: str | None
    document_type: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this document."""
        return asdict(self)
