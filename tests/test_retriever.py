from typing import Any

import numpy as np
import pytest

pytest.importorskip("chromadb")

from processing.embeddings import EmbeddingError
from retrieval.retriever import (
    EmptyQueryError,
    RetrievalConfigurationError,
    Retriever,
    close_retriever,
    initialize_retriever,
)
from retrieval.vector_store import VectorStore


class KeywordModel:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return 2

    def encode(self, texts: list[str], **_: Any) -> np.ndarray:
        self.calls.append(texts)
        return np.array(
            [[1.0, 0.0] if "retrieval" in text.casefold() else [0.0, 1.0] for text in texts],
            dtype=np.float32,
        )


def make_chunk(chunk_id: str, text: str, index: int) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "document_id": f"doc-{index}",
        "text": text,
        "title": f"Document {index}",
        "source": f"source-{index}.txt",
        "section": None,
        "chunk_index": index,
    }


def test_retriever_returns_ranked_metadata_and_respects_top_k(tmp_path) -> None:
    model = KeywordModel()
    store = VectorStore(tmp_path / "db", "test_chunks")
    chunks = [make_chunk("relevant", "retrieval semantics", 0), make_chunk("other", "cooking notes", 1)]
    store.upsert(chunks, np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), "test-model")
    retriever = Retriever(store, model_name="test-model", model_loader=lambda *_a, **_kw: model)

    try:
        results = retriever.retrieve("How does retrieval work?", top_k=1)

        assert len(results) == 1
        assert results[0]["chunk_id"] == "relevant"
        assert results[0]["document_id"] == "doc-0"
        assert results[0]["title"] == "Document 0"
        assert results[0]["source"] == "source-0.txt"
        assert results[0]["section"] is None
        assert results[0]["score"] == pytest.approx(1.0)
        assert model.calls == [["How does retrieval work?"]]
    finally:
        store.close()


@pytest.mark.parametrize("query", ["", "  ", None])
def test_retriever_rejects_empty_queries(tmp_path, query: Any) -> None:
    store = VectorStore(tmp_path / "db", "test_chunks")
    retriever = Retriever(store, model_name="test-model", model_loader=lambda *_a, **_kw: pytest.fail())
    try:
        with pytest.raises(EmptyQueryError):
            retriever.retrieve(query)
    finally:
        store.close()


def test_empty_collection_returns_no_results_without_loading_model(tmp_path) -> None:
    store = VectorStore(tmp_path / "db", "test_chunks")
    retriever = Retriever(store, model_name="test-model", model_loader=lambda *_a, **_kw: pytest.fail())
    try:
        assert retriever.retrieve("A question") == []
    finally:
        store.close()


def test_retriever_rejects_non_positive_top_k(tmp_path) -> None:
    store = VectorStore(tmp_path / "db", "test_chunks")
    retriever = Retriever(store)
    try:
        with pytest.raises(ValueError, match="positive integer"):
            retriever.retrieve("A question", top_k=0)
    finally:
        store.close()


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_retriever_rejects_invalid_top_k_values(tmp_path, top_k: Any) -> None:
    store = VectorStore(tmp_path / "db", "test_chunks")
    retriever = Retriever(store)
    try:
        with pytest.raises(ValueError, match="positive integer"):
            retriever.retrieve("A question", top_k=top_k)
    finally:
        store.close()


def test_model_loading_failure_is_reported(tmp_path) -> None:
    def unavailable_model(*_: Any, **__: Any) -> Any:
        raise EmbeddingError("model files are unavailable")

    store = VectorStore(tmp_path / "db", "test_chunks")
    store.upsert(
        [make_chunk("relevant", "retrieval semantics", 0)],
        np.array([[1.0, 0.0]], dtype=np.float32),
        "test-model",
    )
    retriever = Retriever(store, model_name="test-model", model_loader=unavailable_model)
    try:
        with pytest.raises(EmbeddingError, match="unavailable"):
            retriever.retrieve("How does retrieval work?")
    finally:
        store.close()


def test_initialize_retriever_requires_existing_database(tmp_path) -> None:
    missing_path = tmp_path / "not-created"
    try:
        with pytest.raises(RetrievalConfigurationError, match="Run `python -m retrieval.indexer`"):
            initialize_retriever(db_path=missing_path)
        assert not missing_path.exists()
    finally:
        close_retriever()


def test_initialize_retriever_requires_existing_collection(tmp_path) -> None:
    db_path = tmp_path / "db"
    other_collection = VectorStore(db_path, "other_collection")
    other_collection.close()
    try:
        with pytest.raises(RetrievalConfigurationError, match="unavailable"):
            initialize_retriever(db_path=db_path, collection_name="document_chunks")
    finally:
        close_retriever()


def test_very_long_query_is_accepted_by_retriever(tmp_path) -> None:
    model = KeywordModel()
    store = VectorStore(tmp_path / "db", "test_chunks")
    store.upsert(
        [make_chunk("relevant", "retrieval semantics", 0)],
        np.array([[1.0, 0.0]], dtype=np.float32),
        "test-model",
    )
    retriever = Retriever(store, model_name="test-model", model_loader=lambda *_a, **_kw: model)
    try:
        long_query = ("retrieval context " * 1_000).strip()
        results = retriever.retrieve(long_query, top_k=1)
        assert len(results) == 1
        assert model.calls == [[long_query]]
    finally:
        store.close()
