"""Batch ingestion and JSONL persistence."""

import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from document_ingestion.cleaning import clean_documents, documents_as_jsonl
from document_ingestion.loaders import IngestionError, SUPPORTED_EXTENSIONS, load_source
from document_ingestion.models import Document

logger = logging.getLogger(__name__)
DEFAULT_OUTPUT = Path("data") / "processed" / "documents.jsonl"


@dataclass
class IngestionResult:
    documents: list[Document]
    errors: list[str]
    output_path: Path


def _expand_sources(sources: Iterable[str | Path]) -> list[str | Path]:
    expanded: list[str | Path] = []
    for source in sources:
        source_text = str(source)
        if source_text.startswith(("http://", "https://")):
            expanded.append(source_text)
            continue
        path = Path(source)
        if path.is_dir():
            expanded.extend(
                candidate
                for candidate in sorted(path.rglob("*"))
                if candidate.is_file() and candidate.suffix.casefold() in SUPPORTED_EXTENSIONS
            )
        else:
            expanded.append(path)
    return expanded


def save_documents(documents: Iterable[Document], output_path: str | Path = DEFAULT_OUTPUT) -> Path:
    destination = Path(output_path)
    temporary_path: str | None = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        serialized = documents_as_jsonl(documents)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as temporary_file:
            temporary_path = temporary_file.name
            temporary_file.write(serialized)
        os.replace(temporary_path, destination)
    except OSError as exc:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise IngestionError(f"Unable to save processed documents to {destination}: {exc}") from exc
    logger.info("Saved %d documents to %s", serialized.count("\n"), destination)
    return destination


def ingest_sources(
    sources: Iterable[str | Path],
    output_path: str | Path = DEFAULT_OUTPUT,
) -> IngestionResult:
    loaded: list[Document] = []
    errors: list[str] = []
    for source in _expand_sources(sources):
        try:
            documents = load_source(source)
            loaded.extend(documents)
            logger.info("Loaded %d document(s) from %s", len(documents), source)
        except IngestionError as exc:
            message = str(exc)
            errors.append(message)
            logger.error("%s", message)

    cleaned = clean_documents(loaded)
    saved_path = save_documents(cleaned, output_path)
    return IngestionResult(documents=cleaned, errors=errors, output_path=saved_path)
