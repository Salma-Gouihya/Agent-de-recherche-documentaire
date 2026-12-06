from typing import Any

import numpy as np
import pytest

pytest.importorskip("chromadb")

from retrieval.indexer import index_chunks, load_chunks
from retrieval.vector_store import VectorStore


class FixedModel:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return 2

    def encode(self, texts: list[str], **_: Any) -> np.ndarray:
        self.calls.append(texts)
        return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)


def make_chunk(chunk_id: str) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "document_id": "doc-1",
        "text": f"Text for {chunk_id}",
        "title": "Test document",
        "source": "test.txt",
        "section": None,
        "chunk_index": int(chunk_id[-1]),
    }


def test_indexer_batches_embeddings_and_skips_existing_chunks(tmp_path) -> None:
    chunks = [make_chunk(f"chunk-{index}") for index in range(3)]
    model = FixedModel()
    loads = []

    def model_loader(*_: Any, **__: Any) -> FixedModel:
        loads.append(True)
        return model

    store = VectorStore(tmp_path / "db", "test_chunks")
    try:
        result = index_chunks(
            chunks,
            store,
            model_name="test-model",
            batch_size=2,
            model_loader=model_loader,
        )

        assert result.added_chunks == 3
        assert result.already_present == 0
        assert result.collection_count == 3
        assert [len(call) for call in model.calls] == [2, 1]

        repeated = index_chunks(
            chunks,
            store,
            model_name="test-model",
            model_loader=lambda *_a, **_kw: pytest.fail("Existing vectors should be reused"),
        )
        assert repeated.added_chunks == 0
        assert repeated.already_present == 3
        assert len(loads) == 1
    finally:
        store.close()


def test_indexer_rejects_incomplete_or_duplicate_chunks(tmp_path) -> None:
    store = VectorStore(tmp_path / "db", "test_chunks")
    try:
        with pytest.raises(ValueError, match="missing"):
            index_chunks([{"chunk_id": "bad"}], store, model_loader=lambda *_a, **_kw: pytest.fail())
        with pytest.raises(ValueError, match="Duplicate chunk_id"):
            index_chunks([make_chunk("chunk-1"), make_chunk("chunk-1")], store)
        incomplete = make_chunk("chunk-1")
        incomplete.pop("section")
        with pytest.raises(ValueError, match="section"):
            index_chunks([incomplete], store)
    finally:
        store.close()


def test_load_chunks_reports_missing_or_invalid_files(tmp_path) -> None:
    with pytest.raises(ValueError, match="Unable to read chunks"):
        load_chunks(tmp_path / "missing.json")

    malformed = tmp_path / "invalid.json"
    malformed.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_chunks(malformed)
