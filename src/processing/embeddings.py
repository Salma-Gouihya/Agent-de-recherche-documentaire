"""Sentence-transformer loading, embedding generation, and retrieval metrics."""

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

logger = logging.getLogger(__name__)
DEFAULT_MODELS = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)


class EmbeddingError(RuntimeError):
    """Raised when an embedding model cannot load or return valid vectors."""


@dataclass(frozen=True)
class RetrievalQuestion:
    question: str
    relevant_document_ids: frozenset[str]
    language: str | None = None


def load_model(
    model_name: str,
    device: str = "cpu",
    cache_folder: str | None = None,
    local_files_only: bool = False,
) -> Any:
    """Load one sentence-transformer model; the library cache prevents repeat downloads."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingError(
            "Embedding support requires sentence-transformers; install `.[embeddings]`."
        ) from exc

    try:
        return SentenceTransformer(
            model_name,
            device=device,
            cache_folder=cache_folder,
            model_kwargs={"local_files_only": local_files_only},
        )
    except Exception as exc:
        raise EmbeddingError(f"Unable to load embedding model {model_name}: {exc}") from exc


def get_model_embedding_dimension(model: Any) -> int | None:
    """Use the current Sentence Transformers API with a fallback for older supported releases."""
    getter = getattr(model, "get_embedding_dimension", None)
    if not callable(getter):
        getter = getattr(model, "get_sentence_embedding_dimension", None)
    if not callable(getter):
        raise EmbeddingError("Embedding model does not expose an embedding-dimension method.")
    return getter()


def generate_embeddings(
    texts: Sequence[str],
    model_name: str | None = None,
    model: Any | None = None,
    device: str = "cpu",
    batch_size: int = 32,
    cache_folder: str | None = None,
    local_files_only: bool = False,
) -> np.ndarray:
    """Encode texts and return a finite, L2-normalized float32 matrix."""
    if not texts:
        raise ValueError("At least one text is required to generate embeddings")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    if model is None:
        if not model_name:
            raise ValueError("model_name is required when no model instance is provided")
        model = load_model(model_name, device, cache_folder, local_files_only)

    try:
        vectors = np.asarray(
            model.encode(
                list(texts),
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
    except Exception as exc:
        raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

    if vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] == 0:
        raise EmbeddingError(f"Expected an (n_texts, dimension) matrix; got shape {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise EmbeddingError("Embedding model returned non-finite vector values")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        raise EmbeddingError("Embedding model returned a zero-length vector")
    vectors = vectors / norms[:, np.newaxis]
    return vectors


def evaluate_retrieval(
    questions: Sequence[RetrievalQuestion],
    chunk_document_ids: Sequence[str],
    chunk_embeddings: np.ndarray,
    question_embeddings: np.ndarray,
    top_k: int = 5,
) -> dict[str, float]:
    """Compute document-level Recall@k and MRR from cosine-ranked chunks."""
    if not questions:
        raise ValueError("At least one labeled question is required")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if chunk_embeddings.ndim != 2 or question_embeddings.ndim != 2:
        raise ValueError("Embedding inputs must be two-dimensional")
    if chunk_embeddings.shape[0] != len(chunk_document_ids):
        raise ValueError("Each chunk embedding must have a document ID")
    if question_embeddings.shape[0] != len(questions):
        raise ValueError("Each question must have one embedding")
    if chunk_embeddings.shape[1] != question_embeddings.shape[1]:
        raise ValueError("Chunk and question embedding dimensions do not match")
    if not np.isfinite(chunk_embeddings).all() or not np.isfinite(question_embeddings).all():
        raise ValueError("Embedding inputs contain non-finite values")

    recalls = []
    reciprocal_ranks = []
    search_started = time.perf_counter()
    for question, query_vector in zip(questions, question_embeddings):
        if not question.relevant_document_ids:
            raise ValueError(f"Question has no relevant document IDs: {question.question}")
        similarities = chunk_embeddings @ query_vector
        ranked_chunks = np.argsort(-similarities, kind="stable")[:top_k]
        ranked_documents = [chunk_document_ids[index] for index in ranked_chunks]
        found = set(ranked_documents) & question.relevant_document_ids
        recalls.append(len(found) / len(question.relevant_document_ids))
        first_relevant_rank = next(
            (rank for rank, doc_id in enumerate(ranked_documents, start=1)
             if doc_id in question.relevant_document_ids),
            None,
        )
        reciprocal_ranks.append(0.0 if first_relevant_rank is None else 1.0 / first_relevant_rank)

    search_seconds = time.perf_counter() - search_started
    return {
        f"recall_at_{top_k}": float(np.mean(recalls)),
        "mrr": float(np.mean(reciprocal_ranks)),
        "search_seconds": search_seconds,
    }


ModelLoader = Callable[..., Any]
