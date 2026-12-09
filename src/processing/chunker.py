"""Split processed documents into bounded, overlapping text chunks."""

import argparse
import hashlib
import json
import logging
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)
DEFAULT_INPUT = Path("data") / "processed" / "documents.jsonl"
DEFAULT_OUTPUT = Path("data") / "processed" / "chunks.json"
DEFAULT_CONFIGS = ((300, 50), (500, 100), (800, 150))


@dataclass(frozen=True)
class ChunkConfig:
    chunk_size: int
    overlap: int

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if self.overlap < 0:
            raise ValueError("overlap cannot be negative")
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    text: str
    title: str
    source: str
    section: str | None
    chunk_index: int
    chunk_size: int
    overlap: int
    char_start: int
    char_end: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _choose_end(text: str, start: int, limit: int) -> int:
    """Prefer paragraph, sentence, or word boundaries near the chunk limit."""
    minimum = start + max(1, (limit - start) // 2)

    paragraph = text.rfind("\n\n", minimum, limit)
    if paragraph >= 0:
        return paragraph + 2

    sentence_ends = list(re.finditer(r"""[.!?]["'”’)\]]*(?:\s+|$)""", text[minimum:limit]))
    if sentence_ends:
        return minimum + sentence_ends[-1].end()

    whitespace = max(text.rfind(" ", minimum, limit), text.rfind("\n", minimum, limit), text.rfind("\t", minimum, limit))
    if whitespace >= 0:
        return whitespace + 1
    return limit


def chunk_document(document: dict[str, Any], config: ChunkConfig) -> list[Chunk]:
    """Chunk a Sprint 1 document while preserving its source metadata."""
    required = ("document_id", "title", "content", "source")
    missing = [field for field in required if field not in document]
    if missing:
        raise ValueError(f"Document is missing required fields: {', '.join(missing)}")
    metadata = document.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Document metadata must be a dictionary")
    content = document["content"]
    if not isinstance(content, str):
        raise ValueError("Document content must be a string")
    if not content.strip():
        return []

    chunks: list[Chunk] = []
    start = 0
    while start < len(content):
        limit = min(start + config.chunk_size, len(content))
        end = limit if limit == len(content) else _choose_end(content, start, limit)
        if end <= start:
            raise RuntimeError("Chunk boundary selection did not advance")

        text = content[start:end]
        if text.strip():
            index = len(chunks)
            identity = "\0".join(
                (str(document["document_id"]), str(config.chunk_size), str(config.overlap),
                 str(index), str(start), str(end), text)
            )
            chunks.append(
                Chunk(
                    chunk_id=hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                    document_id=str(document["document_id"]),
                    text=text,
                    title=str(document["title"]),
                    source=str(document["source"]),
                    section=document.get("section"),
                    chunk_index=index,
                    chunk_size=config.chunk_size,
                    overlap=config.overlap,
                    char_start=start,
                    char_end=end,
                    metadata=metadata.copy(),
                )
            )

        if end == len(content):
            break
        start = end - config.overlap

    return chunks


def chunk_documents(
    documents: Iterable[dict[str, Any]],
    config: ChunkConfig,
) -> list[Chunk]:
    """Chunk an iterable of normalized documents in input order."""
    return [chunk for document in documents for chunk in chunk_document(document, config)]


def load_documents(path: str | Path = DEFAULT_INPUT) -> list[dict[str, Any]]:
    """Read Sprint 1 JSONL documents, reporting the line for malformed input."""
    documents = []
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    document = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number} of {path}: {exc}") from exc
                if not isinstance(document, dict):
                    raise ValueError(f"Expected a JSON object on line {line_number} of {path}")
                documents.append(document)
    except OSError as exc:
        raise OSError(f"Unable to read processed documents from {path}: {exc}") from exc
    return documents


def save_chunks(chunks: Iterable[Chunk], path: str | Path = DEFAULT_OUTPUT) -> Path:
    """Atomically save chunks and metadata as a JSON array."""
    destination = Path(path)
    temporary_path: str | None = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary_path = stream.name
            json.dump([chunk.to_dict() for chunk in chunks], stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary_path, destination)
    except OSError as exc:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise OSError(f"Unable to save chunks to {destination}: {exc}") from exc
    logger.info("Saved chunks to %s", destination)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="Chunk the processed JSONL corpus.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=100)
    args = parser.parse_args()

    documents = load_documents(args.input)
    chunks = chunk_documents(documents, ChunkConfig(args.chunk_size, args.overlap))
    save_chunks(chunks, args.output)
    print(f"Created {len(chunks)} chunks from {len(documents)} documents: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
