"""Text normalization and content-based duplicate removal."""

import hashlib
import json
import logging
import re
import unicodedata
from collections.abc import Iterable

from document_ingestion.models import Document

logger = logging.getLogger(__name__)


def normalize_text(value: str) -> str:
    """Remove control artifacts and normalize whitespace without joining paragraphs."""
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = []
    for character in value:
        category = unicodedata.category(character)
        if character == "\ufffd":
            continue
        if category.startswith("C") and character not in "\t\n":
            continue
        cleaned.append(character)

    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in "".join(cleaned).split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _duplicate_key(content: str) -> str:
    canonical = " ".join(content.casefold().split())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def clean_documents(documents: Iterable[Document]) -> list[Document]:
    """Normalize documents, discard empty content, and merge duplicate provenance."""
    unique: list[Document] = []
    by_content: dict[str, Document] = {}

    for document in documents:
        document.title = normalize_text(document.title)
        document.content = normalize_text(document.content)
        if not document.content:
            logger.debug("Skipping empty document from %s", document.source)
            continue

        key = _duplicate_key(document.content)
        existing = by_content.get(key)
        if existing is None:
            by_content[key] = document
            unique.append(document)
            continue

        provenance = {
            "source": document.source,
            "section": document.section,
            "document_type": document.document_type,
            "metadata": document.metadata,
        }
        alternatives = existing.metadata.setdefault("duplicate_sources", [])
        if provenance not in alternatives:
            alternatives.append(provenance)
        logger.info("Removed duplicate content from %s", document.source)

    return unique


def documents_as_jsonl(documents: Iterable[Document]) -> str:
    """Serialize documents as UTF-8-ready JSON Lines."""
    return "".join(
        json.dumps(document.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
        for document in documents
    )
