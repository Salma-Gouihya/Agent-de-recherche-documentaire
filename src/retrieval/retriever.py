"""Semantic search over the configured persistent Chroma collection."""

from pathlib import Path
from typing import Any, Callable

from processing.embeddings import (
    EmbeddingError,
    generate_embeddings,
    get_model_embedding_dimension,
    load_model,
)
from retrieval.config import (
    DEFAULT_DB_PATH,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DEVICE,
    DEFAULT_EMBEDDING_MODEL,
)
from retrieval.vector_store import EmbeddingCompatibilityError, VectorStore, VectorStoreError

ModelLoader = Callable[..., Any]


class RetrievalError(RuntimeError):
    """Raised when a configured semantic search cannot be completed."""


class EmptyQueryError(ValueError):
    """Raised when retrieval receives an empty question."""


class RetrievalConfigurationError(RetrievalError):
    """Raised when the model and vector collection are missing or incompatible."""


class Retriever:
    """Lazy model wrapper for searches against one persistent vector collection."""

    def __init__(
        self,
        store: VectorStore,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str = DEFAULT_DEVICE,
        cache_folder: str | None = None,
        local_files_only: bool = False,
        model_loader: ModelLoader = load_model,
    ) -> None:
        self.store = store
        self.model_name = model_name
        self.device = device
        self.cache_folder = cache_folder
        self.local_files_only = local_files_only
        self.model_loader = model_loader
        self._model: Any | None = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        expected_dimension = self.store.validate_model(self.model_name)
        try:
            model = self.model_loader(
                self.model_name,
                device=self.device,
                cache_folder=self.cache_folder,
                local_files_only=self.local_files_only,
            )
            actual_dimension = get_model_embedding_dimension(model)
        except (EmbeddingError, VectorStoreError):
            raise
        except Exception as exc:
            raise RetrievalConfigurationError(
                f"Unable to load embedding model {self.model_name!r}: {exc}"
            ) from exc
        if actual_dimension != expected_dimension:
            raise EmbeddingCompatibilityError(
                f"Model dimension {actual_dimension} does not match collection dimension "
                f"{expected_dimension}."
            )
        self._model = model
        return model

    def warm_up(self) -> None:
        """Load and validate the model before measuring query latency or serving traffic."""
        if self.store.count:
            self._load_model()

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise EmptyQueryError("query must be a non-empty string")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if self.store.count == 0:
            return []

        model = self._load_model()
        try:
            embedding = generate_embeddings([query.strip()], model=model, batch_size=1)[0]
            return self.store.query(embedding, top_k=top_k)
        except (EmbeddingError, VectorStoreError):
            raise
        except Exception as exc:
            raise RetrievalError(f"Semantic retrieval failed: {exc}") from exc


_default_retriever: Retriever | None = None


def initialize_retriever(
    db_path: str | Path = DEFAULT_DB_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str = DEFAULT_DEVICE,
    cache_folder: str | None = None,
    local_files_only: bool = False,
) -> Retriever:
    """Initialize the module-level retriever; the model loads only on first non-empty search."""
    global _default_retriever
    previous = _default_retriever
    _default_retriever = None
    if previous is not None:
        previous.store.close()
    try:
        store = VectorStore(db_path, collection_name, create_if_missing=False)
    except VectorStoreError as exc:
        raise RetrievalConfigurationError(
            f"Retrieval database or collection is unavailable at {db_path!s}/"
            f"{collection_name!r}: {exc}"
        ) from exc
    _default_retriever = Retriever(
        store,
        model_name=model_name,
        device=device,
        cache_folder=cache_folder,
        local_files_only=local_files_only,
    )
    return _default_retriever


def retrieve_documents(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Search the initialized collection; score is cosine similarity, not a probability."""
    if _default_retriever is None:
        raise RetrievalConfigurationError(
            "Call initialize_retriever() before retrieve_documents()."
        )
    return _default_retriever.retrieve(query, top_k)


def close_retriever() -> None:
    """Close the default Chroma client and clear its module-level configuration."""
    global _default_retriever
    current = _default_retriever
    _default_retriever = None
    if current is not None:
        current.store.close()
