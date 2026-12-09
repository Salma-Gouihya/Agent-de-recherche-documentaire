"""Persistent ChromaDB storage with explicit cosine-distance semantics."""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from retrieval.config import DEFAULT_COLLECTION_NAME, DEFAULT_DB_PATH


class VectorStoreError(RuntimeError):
    """Raised when the persistent vector store cannot be used safely."""


class EmbeddingCompatibilityError(VectorStoreError):
    """Raised when stored and requested embedding configurations differ."""


class VectorStore:
    """Chroma collection that stores caller-generated embeddings and chunk metadata."""

    def __init__(
        self,
        path: str | Path = DEFAULT_DB_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        create_if_missing: bool = True,
    ) -> None:
        if not collection_name or len(collection_name) < 3 or len(collection_name) > 63:
            raise ValueError("collection_name must contain between 3 and 63 characters")
        try:
            import chromadb
        except ImportError as exc:
            raise VectorStoreError("ChromaDB is required; install the `retrieval` extra.") from exc

        self.path = Path(path)
        self.collection_name = collection_name
        if not create_if_missing and (
            not self.path.is_dir() or not (self.path / "chroma.sqlite3").is_file()
        ):
            raise VectorStoreError(
                f"Persistent Chroma database not found at {self.path}. "
                "Run `python -m retrieval.indexer` before retrieval."
            )
        client = None
        try:
            if create_if_missing:
                self.path.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.path.resolve()))
            self.client = client
            if create_if_missing:
                self.collection = self.client.get_or_create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"},
                    embedding_function=None,
                )
            else:
                self.collection = self.client.get_collection(
                    name=collection_name,
                    embedding_function=None,
                )
        except Exception as exc:
            close_error = None
            if client is not None:
                try:
                    client.close()
                except Exception as close_exc:
                    close_error = close_exc
            message = f"Unable to open Chroma collection {collection_name!r}: {exc}"
            if close_error is not None:
                message += f"; client cleanup also failed: {close_error}"
            raise VectorStoreError(message) from exc

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self.collection.metadata or {})

    @property
    def distance_space(self) -> str | None:
        configuration = self.collection.configuration
        hnsw = configuration.get("hnsw") if isinstance(configuration, dict) else None
        space = hnsw.get("space") if isinstance(hnsw, dict) else None
        return space if isinstance(space, str) else None

    @property
    def count(self) -> int:
        try:
            return int(self.collection.count())
        except Exception as exc:
            raise VectorStoreError(f"Unable to count collection {self.collection_name!r}: {exc}") from exc

    @property
    def embedding_model(self) -> str | None:
        value = self.metadata.get("embedding_model")
        return value if isinstance(value, str) else None

    @property
    def embedding_dimension(self) -> int | None:
        value = self.metadata.get("embedding_dimension")
        return int(value) if isinstance(value, int) else None

    def configure_embeddings(self, model_name: str, dimension: int) -> None:
        if not model_name:
            raise ValueError("model_name cannot be empty")
        if dimension <= 0:
            raise ValueError("embedding dimension must be positive")

        metadata = self.metadata
        count = self.count
        space = self.distance_space
        if space != "cosine":
            raise EmbeddingCompatibilityError(
                f"Collection uses {space!r} distance; expected 'cosine'. Reindex into a fresh collection."
            )
        stored_model = metadata.get("embedding_model")
        stored_dimension = metadata.get("embedding_dimension")
        if stored_model and stored_model != model_name:
            raise EmbeddingCompatibilityError(
                f"Collection uses model {stored_model!r}, not {model_name!r}; reset it explicitly to reindex."
            )
        if stored_dimension is not None and int(stored_dimension) != dimension:
            raise EmbeddingCompatibilityError(
                f"Collection dimension is {stored_dimension}, but model {model_name!r} produces {dimension}."
            )
        if count and not stored_model:
            raise EmbeddingCompatibilityError(
                "Existing vectors have no recorded embedding model; reset the collection before indexing."
            )
        if count:
            stored = self.collection.get(limit=1, include=["embeddings"])
            vectors = stored.get("embeddings")
            if vectors is None or len(vectors) != 1 or len(vectors[0]) != dimension:
                actual = None if not vectors else len(vectors[0])
                raise EmbeddingCompatibilityError(
                    f"Stored vector dimension {actual} does not match model dimension {dimension}."
                )

        metadata = {key: value for key, value in metadata.items() if key != "hnsw:space"}
        metadata.update(
            {
                "embedding_model": model_name,
                "embedding_dimension": dimension,
            }
        )
        try:
            self.collection.modify(metadata=metadata)
        except Exception as exc:
            raise VectorStoreError(f"Unable to save embedding configuration: {exc}") from exc

    def validate_model(self, model_name: str) -> int:
        metadata = self.metadata
        if self.distance_space != "cosine":
            raise EmbeddingCompatibilityError("Collection is not configured for cosine distance.")
        stored_model = metadata.get("embedding_model")
        if stored_model != model_name:
            raise EmbeddingCompatibilityError(
                f"Collection uses embedding model {stored_model!r}; requested {model_name!r}."
            )
        dimension = self.embedding_dimension
        if dimension is None or dimension <= 0:
            raise EmbeddingCompatibilityError("Collection has no valid recorded embedding dimension.")
        if self.count:
            stored = self.collection.get(limit=1, include=["embeddings"])
            vectors = stored.get("embeddings")
            if vectors is None or len(vectors) != 1 or len(vectors[0]) != dimension:
                raise EmbeddingCompatibilityError("Stored vectors do not match the recorded dimension.")
        return dimension

    def existing_ids(self, ids: Sequence[str]) -> set[str]:
        if not ids:
            return set()
        try:
            result = self.collection.get(ids=list(ids), include=[])
            return set(result["ids"])
        except Exception as exc:
            raise VectorStoreError(f"Unable to check existing chunk IDs: {exc}") from exc

    def upsert(
        self,
        chunks: Sequence[dict[str, Any]],
        embeddings: np.ndarray,
        model_name: str,
    ) -> None:
        if not chunks:
            return
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("There must be one 2D embedding row for each chunk")
        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings must contain only finite numbers")
        if np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Embeddings must not contain zero-length vectors")
        dimension = int(vectors.shape[1])

        ids = []
        documents = []
        metadatas = []
        for chunk in chunks:
            required = (
                "chunk_id",
                "document_id",
                "text",
                "title",
                "source",
                "section",
                "chunk_index",
            )
            missing = [field for field in required if field not in chunk]
            if missing:
                raise ValueError(f"Chunk is missing required fields: {', '.join(missing)}")
            for field in ("chunk_id", "document_id", "text", "title", "source"):
                if not isinstance(chunk[field], str) or not chunk[field].strip():
                    raise ValueError(f"Chunk field {field!r} must be a non-empty string")
            if chunk["section"] is not None and not isinstance(chunk["section"], str):
                raise ValueError("Chunk section must be a string or None")
            if (
                not isinstance(chunk["chunk_index"], int)
                or isinstance(chunk["chunk_index"], bool)
                or chunk["chunk_index"] < 0
            ):
                raise ValueError("Chunk chunk_index must be a non-negative integer")
            ids.append(chunk["chunk_id"])
            documents.append(chunk["text"])
            chroma_metadata = {
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "title": chunk["title"],
                "source": chunk["source"],
                "section": "" if chunk["section"] is None else chunk["section"],
                "chunk_index": chunk["chunk_index"],
            }

            source_metadata = chunk.get("metadata", {})
            if not isinstance(source_metadata, dict):
                raise ValueError("Chunk metadata must be a dictionary")

            for key, value in source_metadata.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("Metadata keys must be non-empty strings")
                if value is None:
                    continue
                if not isinstance(value, (str, int, float, bool)):
                    raise ValueError(
                        f"Unsupported metadata value for {key!r}: "
                        "expected a string, number, boolean or None"
                    )
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError(f"Metadata value for {key!r} must be finite")

                chroma_metadata[f"source_meta_{key}"] = value

            metadatas.append(chroma_metadata)
        if len(set(ids)) != len(ids):
            raise ValueError("Chunk IDs must be unique within an upsert batch")
        self.configure_embeddings(model_name, dimension)
        try:
            self.collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=vectors,
            )
        except Exception as exc:
            raise VectorStoreError(f"Unable to upsert {len(chunks)} chunks: {exc}") from exc

    def query(self, embedding: Sequence[float], top_k: int = 3) -> list[dict[str, Any]]:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if self.count == 0:
            return []
        vector = np.asarray(embedding, dtype=np.float32)
        if vector.ndim != 1 or not np.isfinite(vector).all():
            raise ValueError("Query embedding must be a finite one-dimensional vector")
        if np.linalg.norm(vector) == 0:
            raise ValueError("Query embedding must not be a zero-length vector")
        dimension = self.validate_model(self.embedding_model or "")
        if vector.shape[0] != dimension:
            raise EmbeddingCompatibilityError(
                f"Query vector dimension {vector.shape[0]} does not match collection dimension {dimension}."
            )
        try:
            response = self.collection.query(
                query_embeddings=[vector.tolist()],
                n_results=min(top_k, self.count),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Chroma query failed: {exc}") from exc

        ids = response["ids"][0]
        texts = response["documents"][0]
        metadatas = response["metadatas"][0]
        distances = response["distances"][0]
        results = []
        for chunk_id, text, metadata, distance in zip(ids, texts, metadatas, distances):
            if not isinstance(metadata, dict) or text is None or distance is None:
                raise VectorStoreError("Chroma returned an incomplete search result")
            required_metadata = {
                "chunk_id",
                "document_id",
                "title",
                "source",
                "section",
                "chunk_index",
            }
            missing = sorted(required_metadata - metadata.keys())
            if missing:
                raise VectorStoreError(
                    f"Chroma returned incomplete metadata for chunk {chunk_id!r}: "
                    f"missing {', '.join(missing)}"
                )
            if metadata["chunk_id"] != chunk_id:
                raise VectorStoreError(f"Chroma metadata ID does not match stored ID {chunk_id!r}")
            for field in ("document_id", "title", "source"):
                if not isinstance(metadata[field], str) or not metadata[field].strip():
                    raise VectorStoreError(f"Chroma returned invalid {field!r} metadata for {chunk_id!r}")
            if not isinstance(metadata["section"], str):
                raise VectorStoreError(f"Chroma returned invalid 'section' metadata for {chunk_id!r}")
            if (
                not isinstance(metadata["chunk_index"], int)
                or isinstance(metadata["chunk_index"], bool)
                or metadata["chunk_index"] < 0
            ):
                raise VectorStoreError(f"Chroma returned invalid 'chunk_index' metadata for {chunk_id!r}")
            distance_value = float(distance)
            if not math.isfinite(distance_value):
                raise VectorStoreError(f"Chroma returned an invalid cosine distance for {chunk_id!r}")
            source_metadata = {
                key[len("source_meta_"):]: value
                for key, value in metadata.items()
                if key.startswith("source_meta_")
            }

            results.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": metadata["document_id"],
                    "text": text,
                    "title": metadata["title"],
                    "source": metadata["source"],
                    "section": metadata["section"] or None,
                    "chunk_index": int(metadata["chunk_index"]),
                    "metadata": source_metadata,
                    "score": 1.0 - distance_value,
                }
            )
        return results

    def reset_collection(self, confirm: bool = False) -> None:
        if not confirm:
            raise ValueError("Collection deletion requires confirm=True.")
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,
            )
        except Exception as exc:
            raise VectorStoreError(f"Unable to reset collection {self.collection_name!r}: {exc}") from exc

    def close(self) -> None:
        try:
            self.client.close()
        except Exception as exc:
            raise VectorStoreError(f"Unable to close Chroma client: {exc}") from exc
