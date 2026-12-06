"""Batch indexing of processed chunks into the persistent Chroma collection."""

import argparse
import gc
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from processing.embeddings import (
    EmbeddingError,
    generate_embeddings,
    get_model_embedding_dimension,
    load_model,
)
from retrieval.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHUNKS_PATH,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DB_PATH,
    DEFAULT_DEVICE,
    DEFAULT_EMBEDDING_MODEL,
)
from retrieval.vector_store import EmbeddingCompatibilityError, VectorStore, VectorStoreError

logger = logging.getLogger(__name__)
MODEL_LOADER = Callable[..., Any]


@dataclass(frozen=True)
class IndexResult:
    collection_name: str
    embedding_model: str
    embedding_dimension: int
    requested_chunks: int
    added_chunks: int
    already_present: int
    collection_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_chunks(path: str | Path = DEFAULT_CHUNKS_PATH) -> list[dict[str, Any]]:
    try:
        chunks = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Unable to read chunks from {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in chunks file {path}: {exc}") from exc
    if not isinstance(chunks, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return chunks


def _validate_chunks(chunks: Sequence[dict[str, Any]]) -> None:
    if not chunks:
        raise ValueError("No chunks were provided for indexing")
    required = ("chunk_id", "document_id", "text", "title", "source", "section", "chunk_index")
    ids = set()
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk at position {index} must be a JSON object")
        missing = [field for field in required if field not in chunk]
        if missing:
            raise ValueError(f"Chunk at position {index} is missing: {', '.join(missing)}")
        if not all(isinstance(chunk[field], str) and chunk[field].strip() for field in required[:5]):
            raise ValueError(f"Chunk at position {index} has an empty or invalid text/metadata field")
        if chunk["section"] is not None and not isinstance(chunk["section"], str):
            raise ValueError(f"Chunk at position {index} has an invalid section")
        if (
            not isinstance(chunk["chunk_index"], int)
            or isinstance(chunk["chunk_index"], bool)
            or chunk["chunk_index"] < 0
        ):
            raise ValueError(f"Chunk at position {index} has an invalid chunk_index")
        if chunk["chunk_id"] in ids:
            raise ValueError(f"Duplicate chunk_id in input: {chunk['chunk_id']}")
        ids.add(chunk["chunk_id"])


def index_chunks(
    chunks: Sequence[dict[str, Any]],
    store: VectorStore,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str = DEFAULT_DEVICE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    cache_folder: str | None = None,
    local_files_only: bool = False,
    model_loader: MODEL_LOADER = load_model,
) -> IndexResult:
    """Index missing chunk IDs only; existing vectors are reused after compatibility checks."""
    _validate_chunks(chunks)
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    existing_ids: set[str] = set()
    for offset in range(0, len(chunks), batch_size):
        batch_ids = [str(chunk["chunk_id"]) for chunk in chunks[offset : offset + batch_size]]
        existing_ids.update(store.existing_ids(batch_ids))
    pending = [chunk for chunk in chunks if chunk["chunk_id"] not in existing_ids]

    dimension: int | None = None
    if store.count:
        dimension = store.validate_model(model_name)
    elif store.embedding_model and store.embedding_model != model_name:
        raise EmbeddingCompatibilityError(
            f"Empty collection is configured for {store.embedding_model!r}, not {model_name!r}; "
            "reset it explicitly before changing models."
        )

    if not pending:
        if dimension is None:
            dimension = store.embedding_dimension
        if dimension is None:
            raise EmbeddingCompatibilityError("Existing collection has no recorded embedding dimension.")
        return IndexResult(
            collection_name=store.collection_name,
            embedding_model=model_name,
            embedding_dimension=dimension,
            requested_chunks=len(chunks),
            added_chunks=0,
            already_present=len(chunks),
            collection_count=store.count,
        )

    model = None
    added = 0
    try:
        model = model_loader(
            model_name,
            device=device,
            cache_folder=cache_folder,
            local_files_only=local_files_only,
        )
        model_dimension = get_model_embedding_dimension(model)
        if not isinstance(model_dimension, int) or model_dimension <= 0:
            raise EmbeddingError(f"Model {model_name!r} did not report a valid embedding dimension.")
        if dimension is not None and dimension != model_dimension:
            raise EmbeddingCompatibilityError(
                f"Stored dimension {dimension} does not match model dimension {model_dimension}."
            )
        dimension = model_dimension
        store.configure_embeddings(model_name, dimension)

        for offset in range(0, len(pending), batch_size):
            batch = pending[offset : offset + batch_size]
            embeddings = generate_embeddings(
                [chunk["text"] for chunk in batch],
                model=model,
                batch_size=batch_size,
            )
            if embeddings.shape[1] != dimension:
                raise EmbeddingCompatibilityError(
                    f"Model returned dimension {embeddings.shape[1]}, expected {dimension}."
                )
            store.upsert(batch, embeddings, model_name)
            added += len(batch)
            logger.info("Indexed %d/%d missing chunks", added, len(pending))
    finally:
        if model is not None:
            del model
            gc.collect()

    return IndexResult(
        collection_name=store.collection_name,
        embedding_model=model_name,
        embedding_dimension=dimension,
        requested_chunks=len(chunks),
        added_chunks=added,
        already_present=len(chunks) - added,
        collection_count=store.count,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Index processed chunks in persistent ChromaDB.")
    parser.add_argument("--input", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--cache-folder", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--reset", action="store_true", help="Delete and recreate the selected collection.")
    parser.add_argument("--confirm-reset", action="store_true", help="Required together with --reset.")
    args = parser.parse_args()
    if args.reset != args.confirm_reset:
        parser.error("Collection deletion requires both --reset and --confirm-reset.")

    store = VectorStore(args.db_path, args.collection)
    try:
        if args.reset:
            store.reset_collection(confirm=True)
        chunks = load_chunks(args.input)
        result = index_chunks(
            chunks,
            store,
            model_name=args.model,
            device=args.device,
            batch_size=args.batch_size,
            cache_folder=str(args.cache_folder) if args.cache_folder else None,
            local_files_only=args.local_files_only,
        )
        print(
            f"Indexed {result.collection_count} total chunks "
            f"({result.added_chunks} new, {result.already_present} reused) "
            f"in {result.collection_name}; dimension={result.embedding_dimension}."
        )
        return 0
    except (ValueError, EmbeddingError, VectorStoreError) as exc:
        logger.error("Indexing failed: %s", exc)
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
