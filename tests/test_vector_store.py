import numpy as np
import pytest

pytest.importorskip("chromadb")

from retrieval.vector_store import EmbeddingCompatibilityError, VectorStore, VectorStoreError


def make_chunk(chunk_id: str = "chunk-1") -> dict[str, object]:
    return {
        "chunk_id": chunk_id,
        "document_id": "doc-1",
        "text": "A passage about retrieval.",
        "title": "Retrieval note",
        "source": "notes.txt",
        "section": "Methods",
        "chunk_index": 0,
    }


def test_persistent_collection_metadata_and_reopen(tmp_path) -> None:
    db_path = tmp_path / "vector_db"
    store = VectorStore(db_path, "test_chunks")
    store.upsert([make_chunk()], np.array([[1.0, 0.0]], dtype=np.float32), "test-model")

    assert store.count == 1
    store.close()

    reopened = VectorStore(db_path, "test_chunks")
    try:
        assert reopened.count == 1
        assert reopened.embedding_model == "test-model"
        assert reopened.embedding_dimension == 2
        results = reopened.query([1.0, 0.0])
        assert results[0]["chunk_id"] == "chunk-1"
        assert results[0]["document_id"] == "doc-1"
        assert results[0]["source"] == "notes.txt"
        assert results[0]["section"] == "Methods"
        assert results[0]["score"] == pytest.approx(1.0)
    finally:
        reopened.close()

def test_arxiv_metadata_survives_vector_store_roundtrip(tmp_path) -> None:
    store = VectorStore(tmp_path / "db", "arxiv_test")
    try:
        chunk = {
            **make_chunk(),
            "metadata": {
                "arxiv_id": "2301.12345",
                "authors": "Author A, Author B",
                "categories": "cs.AI, cs.LG",
                "doi": "10.1234/example",
                "update_date": "2023-01-25",
            },
        }

        store.upsert(
            [chunk],
            np.array([[1.0, 0.0]], dtype=np.float32),
            "test-model",
        )

        results = store.query([1.0, 0.0])

        assert results[0]["metadata"] == chunk["metadata"]
    finally:
        store.close()

def test_upsert_is_idempotent_for_existing_chunk_ids(tmp_path) -> None:
    store = VectorStore(tmp_path / "db", "test_chunks")
    try:
        chunk = make_chunk()
        vector = np.array([[1.0, 0.0]], dtype=np.float32)
        store.upsert([chunk], vector, "test-model")
        store.upsert([chunk], vector, "test-model")

        assert store.count == 1
        assert store.existing_ids(["chunk-1", "missing"]) == {"chunk-1"}
    finally:
        store.close()


def test_collection_rejects_incompatible_embedding_model(tmp_path) -> None:
    store = VectorStore(tmp_path / "db", "test_chunks")
    try:
        store.upsert([make_chunk()], np.array([[1.0, 0.0]], dtype=np.float32), "model-a")
        with pytest.raises(EmbeddingCompatibilityError, match="not 'model-b'"):
            store.configure_embeddings("model-b", 2)
    finally:
        store.close()


def test_reset_requires_explicit_confirmation(tmp_path) -> None:
    store = VectorStore(tmp_path / "db", "test_chunks")
    try:
        store.upsert([make_chunk()], np.array([[1.0, 0.0]], dtype=np.float32), "test-model")
        with pytest.raises(ValueError, match="confirm=True"):
            store.reset_collection()
        store.reset_collection(confirm=True)
        assert store.count == 0
    finally:
        store.close()


def test_query_returns_cosine_similarity_not_distance(tmp_path) -> None:
    store = VectorStore(tmp_path / "db", "test_chunks")
    try:
        chunks = [make_chunk("same-direction"), {**make_chunk("orthogonal"), "chunk_index": 1}]
        store.upsert(chunks, np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), "test-model")

        results = store.query([1.0, 0.0], top_k=1)

        assert len(results) == 1
        assert results[0]["chunk_id"] == "same-direction"
        assert results[0]["score"] == pytest.approx(1.0)
        assert results[0]["score"] != pytest.approx(0.0)
    finally:
        store.close()


def test_query_rejects_non_positive_or_non_integer_top_k(tmp_path) -> None:
    store = VectorStore(tmp_path / "db", "test_chunks")
    try:
        for top_k in (0, -1, 1.5, True):
            with pytest.raises(ValueError, match="positive integer"):
                store.query([1.0, 0.0], top_k=top_k)
    finally:
        store.close()


def test_query_reports_missing_persisted_metadata(tmp_path) -> None:
    store = VectorStore(tmp_path / "db", "test_chunks")
    try:
        store.configure_embeddings("test-model", 2)
        store.collection.upsert(
            ids=["broken-chunk"],
            documents=["A passage with incomplete metadata."],
            metadatas=[{"document_id": "doc-1"}],
            embeddings=[[1.0, 0.0]],
        )

        with pytest.raises(VectorStoreError, match="incomplete metadata"):
            store.query([1.0, 0.0])
    finally:
        store.close()
