import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

from retrieval.config import DEFAULT_EMBEDDING_MODEL
from retrieval.evaluator import evaluate_questions, load_questions
from retrieval.indexer import index_chunks, load_chunks
from retrieval.retriever import Retriever
from retrieval.vector_store import VectorStore


def _document_sources() -> set[str]:
    path = Path("data/processed/documents.jsonl")
    return {
        document["source"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for document in [json.loads(line)]
    }


def _model_is_cached() -> bool:
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    model_dir = cache_root / f"models--{DEFAULT_EMBEDDING_MODEL.replace('/', '--')}"
    return model_dir.exists() and any((model_dir / "snapshots").glob("*"))


@pytest.mark.skipif(
    not Path("data/processed/chunks.json").is_file()
    or not Path("data/evaluation/questions.json").is_file()
    or not _model_is_cached(),
    reason="Real chunks, annotations, or the selected model cache are unavailable.",
)
def test_real_corpus_indexing_persistence_and_retrieval(tmp_path) -> None:
    chunks = load_chunks()
    questions = load_questions()
    document_ids = {chunk["document_id"] for chunk in chunks}
    assert all(
        set(question["relevant_document_ids"]) <= document_ids
        for question in questions
    )
    store = VectorStore(tmp_path / "vector_db", "integration_chunks")
    try:
        indexed = index_chunks(
            chunks,
            store,
            model_name=DEFAULT_EMBEDDING_MODEL,
            device="cpu",
            local_files_only=True,
        )
        assert indexed.added_chunks == len(chunks)
        assert indexed.collection_count == len(chunks)
    finally:
        store.close()

    reopened = VectorStore(tmp_path / "vector_db", "integration_chunks")
    try:
        assert reopened.count == len(chunks)
        reindexed = index_chunks(
            chunks,
            reopened,
            model_name=DEFAULT_EMBEDDING_MODEL,
            local_files_only=True,
            model_loader=lambda *_args, **_kwargs: pytest.fail(
                "A same-corpus reindex must not reload the model."
            ),
        )
        assert reindexed.added_chunks == 0
        assert reindexed.already_present == len(chunks)
        assert reindexed.collection_count == len(chunks)
        retriever = Retriever(
            reopened,
            model_name=DEFAULT_EMBEDDING_MODEL,
            device="cpu",
            local_files_only=True,
        )
        reports = {
            top_k: evaluate_questions(questions, retriever, top_k=top_k)
            for top_k in (3, 5, 8)
        }
        assert all(report["question_count"] == len(questions) for report in reports.values())
        assert all(report[f"recall_at_{top_k}"] == 1.0 for top_k, report in reports.items())
        assert all(report["mrr"] == 1.0 for report in reports.values())
        assert all(
            len(row["results"]) <= top_k
            for top_k, report in reports.items()
            for row in report["questions"]
        )
        report = reports[3]
        assert all(row["results"] for row in report["questions"])
        sources = _document_sources()
        for row in report["questions"]:
            for result in row["results"]:
                assert {
                    "chunk_id",
                    "document_id",
                    "text",
                    "title",
                    "source",
                    "section",
                    "score",
                } <= result.keys()
                assert isinstance(result["score"], float)
                assert result["source"] in sources
        assert len(retriever.retrieve("RAG?", top_k=3)) == 3
        assert len(retriever.retrieve(("retrieval context " * 1_000).strip(), top_k=3)) == 3
        assert len(
            retriever.retrieve(
                "What dosage is recommended for quasar plasma therapy?",
                top_k=3,
            )
        ) == 3
    finally:
        reopened.close()
