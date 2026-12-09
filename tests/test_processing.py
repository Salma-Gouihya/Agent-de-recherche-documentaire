import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from processing.benchmark import compare_models_and_chunks, load_questions, save_markdown_report
from processing.chunker import (
    ChunkConfig,
    chunk_document,
    chunk_documents,
    load_documents,
    save_chunks,
)
from processing.embeddings import (
    EmbeddingError,
    RetrievalQuestion,
    evaluate_retrieval,
    generate_embeddings,
    get_model_embedding_dimension,
)


def make_document(content: str = "") -> dict[str, Any]:
    return {
        "document_id": "doc-1",
        "title": "Research title",
        "content": content,
        "source": "paper.pdf",
        "section": "Methods",
        "document_type": "pdf",
    }


@pytest.mark.parametrize(
    ("size", "overlap"),
    [(300, 50), (500, 100), (800, 150)],
)
def test_chunk_sizes_overlap_and_metadata(size: int, overlap: int) -> None:
    sentence = "A research sentence with enough words to reach the next boundary. "
    content = (sentence * 80).strip()
    chunks = chunk_document(make_document(content), ChunkConfig(size, overlap))

    assert len(chunks) > 1
    assert all(0 < len(chunk.text) <= size for chunk in chunks)
    assert all(chunk.title == "Research title" for chunk in chunks)
    assert all(chunk.source == "paper.pdf" for chunk in chunks)
    assert all(chunk.section == "Methods" for chunk in chunks)
    assert all(chunk.document_id == "doc-1" for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    for previous, following in zip(chunks, chunks[1:]):
        assert previous.text[previous.char_end - overlap - previous.char_start:] == following.text[:overlap]
        assert following.char_start == previous.char_end - overlap
    assert chunks[0].text.startswith(content[:20])
    assert chunks[-1].char_end == len(content)


def test_chunks_prefer_paragraph_boundaries() -> None:
    content = "First paragraph has several words.\n\nSecond paragraph has several words.\n\nThird paragraph."
    chunks = chunk_document(make_document(content), ChunkConfig(45, 5))

    assert all(len(chunk.text) <= 45 for chunk in chunks)
    assert "\n\n" in chunks[0].text


def test_chunk_configuration_validation_and_empty_documents() -> None:
    with pytest.raises(ValueError, match="smaller than"):
        ChunkConfig(10, 10)
    assert chunk_document(make_document(" \n\t "), ChunkConfig(10, 2)) == []


def test_jsonl_loading_and_json_chunk_persistence(tmp_path: Path) -> None:
    source = tmp_path / "documents.jsonl"
    source.write_text(json.dumps(make_document("Some document text.")) + "\n", encoding="utf-8")
    chunks = chunk_documents(load_documents(source), ChunkConfig(20, 3))

    output = save_chunks(chunks, tmp_path / "processed" / "chunks.json")

    records = json.loads(output.read_text(encoding="utf-8"))
    assert records[0]["document_id"] == "doc-1"
    assert records[0]["chunk_id"] == chunks[0].chunk_id
    assert records[0]["char_start"] == 0

def test_chunk_preserves_arxiv_metadata() -> None:
    metadata = {
        "arxiv_id": "2301.12345",
        "authors": "Author A, Author B",
        "categories": "cs.AI, cs.LG",
        "doi": "10.1234/example",
        "update_date": "2023-01-25",
    }

    document = {
        **make_document("A scientific abstract about artificial intelligence."),
        "metadata": metadata,
    }

    chunks = chunk_document(document, ChunkConfig(300, 50))

    assert len(chunks) == 1
    assert chunks[0].metadata == metadata
    assert chunks[0].to_dict()["metadata"]["arxiv_id"] == "2301.12345"
    
class FakeModel:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], **kwargs: Any) -> np.ndarray:
        self.calls.append(texts)
        assert kwargs["convert_to_numpy"] is True
        assert kwargs["normalize_embeddings"] is True
        return np.array([[3.0, 4.0] if "target" in text else [0.0, 2.0] for text in texts])


def test_embedding_generation_normalizes_cpu_vectors_and_checks_values() -> None:
    model = FakeModel()
    vectors = generate_embeddings(["target text", "other text"], model=model, batch_size=2)

    assert vectors.shape == (2, 2)
    assert vectors.dtype == np.float32
    assert np.isfinite(vectors).all()
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert model.calls == [["target text", "other text"]]


def test_embedding_generation_rejects_non_finite_vectors() -> None:
    class InvalidModel:
        def encode(self, *_: Any, **__: Any) -> np.ndarray:
            return np.array([[float("nan"), 1.0]])

    with pytest.raises(EmbeddingError, match="non-finite"):
        generate_embeddings(["text"], model=InvalidModel())


def test_model_dimension_helper_prefers_current_api_with_legacy_fallback() -> None:
    class CurrentApi:
        def get_embedding_dimension(self) -> int:
            return 7

        def get_sentence_embedding_dimension(self) -> int:
            pytest.fail("The deprecated API should not be called when the current API exists")

    class LegacyApi:
        def get_sentence_embedding_dimension(self) -> int:
            return 5

    assert get_model_embedding_dimension(CurrentApi()) == 7
    assert get_model_embedding_dimension(LegacyApi()) == 5


def test_retrieval_metrics_use_relevant_document_labels() -> None:
    questions = [RetrievalQuestion("query", frozenset({"doc-2"}))]
    metrics = evaluate_retrieval(
        questions,
        ["doc-1", "doc-2"],
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        np.array([[0.0, 1.0]], dtype=np.float32),
        top_k=1,
    )

    assert metrics["recall_at_1"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["search_seconds"] >= 0


def test_load_questions_requires_relevant_document_labels(tmp_path: Path) -> None:
    question_file = tmp_path / "questions.json"
    question_file.write_text(json.dumps([{"question": "What?", "relevant_document_ids": ["doc-1"]}]))

    assert load_questions(question_file) == [
        RetrievalQuestion("What?", frozenset({"doc-1"}))
    ]

    question_file.write_text(json.dumps([{"question": "What?"}]))
    with pytest.raises(ValueError, match="relevant_document_ids"):
        load_questions(question_file)


def test_comparison_loads_each_model_once_and_selects_by_retrieval() -> None:
    class RetrievalModel:
        def encode(self, texts: list[str], **_: Any) -> np.ndarray:
            return np.array([[1.0, 0.0] if "target" in text else [0.0, 1.0] for text in texts])

    instances: list[RetrievalModel] = []

    def loader(*_: Any, **__: Any) -> RetrievalModel:
        model = RetrievalModel()
        instances.append(model)
        return model

    documents = [
        {**make_document("target fact is here."), "document_id": "target"},
        {**make_document("unrelated passage."), "document_id": "other"},
    ]
    questions = [RetrievalQuestion("target question", frozenset({"target"}), "en")]
    results, selected_model, selected_chunks = compare_models_and_chunks(
        documents,
        questions,
        model_names=["fake-model"],
        configs=[ChunkConfig(300, 50), ChunkConfig(500, 100)],
        model_loader=loader,
        top_k=1,
    )

    assert len(instances) == 1
    assert len(results) == 2
    assert selected_model == "fake-model"
    assert selected_chunks[0].chunk_size in {300, 500}
    assert all(result["recall_at_1"] == 1.0 for result in results)
    assert all(result["embedding_dimension"] == 2 for result in results)
    assert all(result["language_metrics"]["en"]["mrr"] == 1.0 for result in results)


def test_comparison_rejects_relevance_ids_missing_from_corpus() -> None:
    question = RetrievalQuestion("target question", frozenset({"missing"}))

    with pytest.raises(ValueError, match="absent from the corpus"):
        compare_models_and_chunks(
            [make_document("A document")],
            [question],
            model_names=["fake-model"],
            configs=[ChunkConfig(300, 50)],
            model_loader=lambda *_args, **_kwargs: pytest.fail("Model must not load"),
        )


def test_markdown_report_includes_embedding_and_search_timings(tmp_path: Path) -> None:
    chunks = chunk_documents([make_document("A short research passage.")], ChunkConfig(300, 50))
    result = {
        "model": "model-name",
        "language_profile": "multilingual",
        "chunk_size": 300,
        "overlap": 50,
        "embedding_dimension": 384,
        "top_k": 5,
        "recall_at_5": 1.0,
        "mrr": 1.0,
        "model_load_seconds": 1.0,
        "query_embedding_seconds": 0.1,
        "embedding_seconds": 0.2,
        "search_seconds": 0.01,
        "question_count": 10,
        "languages_evaluated": [],
        "language_metrics": {},
    }

    report_path = save_markdown_report([result], "model-name", chunks, tmp_path / "report.md")

    report = report_path.read_text(encoding="utf-8")
    assert "Encodage requêtes (s)" in report
    assert "Encodage chunks (s)" in report
    assert "Recherche (s)" in report
