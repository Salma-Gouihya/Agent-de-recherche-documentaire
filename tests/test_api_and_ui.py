import ast
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from rag.config import ABSTENTION_MESSAGE
from rag.llm_client import EmptyLLMResponseError, LLMApiError
from rag.pipeline import RagPipeline
from ui.client import ApiClientError, RagApiClient


class FakeLLM:
    def __init__(self, reply: str | Exception, model_name: str = "gemini-2.5-flash") -> None:
        self.reply = reply
        self.model_name = model_name

    def generate(self, prompt: str, *, system_instruction: str | None = None) -> str:
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def make_chunk(score: float = 0.75) -> dict[str, Any]:
    return {
        "chunk_id": "chunk-1",
        "document_id": "doc-1",
        "text": "Retrieval-Augmented Generation grounds answers in retrieved passages.",
        "title": "rag_workflow",
        "source": "data/raw/demo/rag_workflow.txt",
        "section": "Overview",
        "chunk_index": 0,
        "score": score,
    }


def test_health_and_ask_endpoints_with_relevant_and_out_of_corpus_queries() -> None:
    def fake_retriever(query: str, _top_k: int) -> list[dict[str, Any]]:
        if "quasar" in query.casefold():
            return [make_chunk(score=0.15)]
        return [make_chunk(score=0.75)]

    pipeline = RagPipeline(
        FakeLLM("Le RAG appuie les réponses sur les documents retrouvés [S1]."),
        retriever_fn=fake_retriever,
        min_relevance_score=0.35,
    )
    app = create_app(pipeline=pipeline)

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["retriever_ready"] is True
        assert health_data["llm_configured"] is True

        ok_resp = client.post("/ask", json={"question": "Qu'est-ce que le RAG ?", "top_k": 3})
        assert ok_resp.status_code == 200
        ok_data = ok_resp.json()
        assert ok_data["abstained"] is False
        assert "[S1]" in ok_data["answer"]
        assert len(ok_data["sources"]) == 1
        assert ok_data["sources"][0]["title"] == "rag_workflow"
        assert ok_data["sources"][0]["section"] == "Overview"
        assert "Retrieval-Augmented Generation" in ok_data["sources"][0]["excerpt"]

        ooc_resp = client.post("/ask", json={"question": "What is quasar plasma therapy?"})
        assert ooc_resp.status_code == 200
        ooc_data = ooc_resp.json()
        assert ooc_data["abstained"] is True
        assert ooc_data["answer"] == ABSTENTION_MESSAGE
        assert ooc_data["sources"] == []


def test_ask_endpoint_validates_empty_question_and_maps_llm_errors() -> None:
    pipeline_api_err = RagPipeline(
        FakeLLM(LLMApiError("Quota exceeded")),
        retriever_fn=lambda _q, _k: [make_chunk(0.80)],
    )
    with TestClient(create_app(pipeline=pipeline_api_err)) as client:
        bad_req = client.post("/ask", json={"question": "   "})
        assert bad_req.status_code == 422

        err_resp = client.post("/ask", json={"question": "Question valide ?"})
        assert err_resp.status_code == 502
        assert "Quota exceeded" in err_resp.json()["detail"]

    pipeline_empty_err = RagPipeline(
        FakeLLM(EmptyLLMResponseError("Empty Gemini output")),
        retriever_fn=lambda _q, _k: [make_chunk(0.80)],
    )
    with TestClient(create_app(pipeline=pipeline_empty_err)) as client:
        err_resp = client.post("/ask", json={"question": "Question valide ?"})
        assert err_resp.status_code == 502


def test_degraded_api_without_pipeline_returns_503(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from rag.config import RagSettings

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    missing_settings = RagSettings(
        gemini_api_key=None,
        db_path=tmp_path / "missing_vector_db",
    )
    with TestClient(create_app(settings=missing_settings)) as client:
        health = client.get("/health").json()
        assert health["status"] == "degraded"
        assert health["retriever_ready"] is False
        assert health["llm_configured"] is False

        resp = client.post("/ask", json={"question": "Une question ?"})
        assert resp.status_code == 503


def test_ui_http_client_communicates_with_fastapi_app() -> None:
    pipeline = RagPipeline(
        FakeLLM("Réponse sourcée [S1]."),
        retriever_fn=lambda _q, _k: [make_chunk(0.77)],
    )
    app = create_app(pipeline=pipeline)

    with TestClient(app) as test_client:
        ui_client = RagApiClient(base_url="http://testserver", http_client=test_client)
        health = ui_client.health()
        assert health["status"] == "ok"

        result = ui_client.ask("Définition du RAG ?", top_k=3)
        assert result["abstained"] is False
        assert result["sources"][0]["title"] == "rag_workflow"

        with pytest.raises(ValueError, match="vide"):
            ui_client.ask("   ")


def test_ui_http_client_handles_api_error_status() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, json={"detail": "Service Gemini indisponible"})

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://testserver") as http_client:
        ui_client = RagApiClient(base_url="http://testserver", http_client=http_client)
        with pytest.raises(ApiClientError, match="Service Gemini indisponible") as exc_info:
            ui_client.ask("Question ?")
        assert exc_info.value.status_code == 502


def test_ui_module_does_not_import_retrieval_or_llm_directly() -> None:
    forbidden_roots = {"retrieval", "rag", "chromadb", "sentence_transformers", "google"}
    for ui_file in (Path("ui/client.py"), Path("ui/app.py")):
        tree = ast.parse(ui_file.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert imported.isdisjoint(forbidden_roots), f"{ui_file} imports forbidden modules: {imported & forbidden_roots}"


def test_api_responses_match_all_fields_expected_by_streamlit_ui() -> None:
    def fake_retriever(query: str, _top_k: int) -> list[dict[str, Any]]:
        if "hors" in query.casefold():
            return [make_chunk(score=0.12)]
        return [make_chunk(score=0.81)]

    pipeline = RagPipeline(
        FakeLLM("Le RAG s'appuie sur les passages retrouvés [S1]."),
        retriever_fn=fake_retriever,
        min_relevance_score=0.35,
    )
    app = create_app(pipeline=pipeline)

    with TestClient(app) as client:
        health_payload = client.get("/health").json()
        assert {"status", "detail", "model", "collection_name"} <= health_payload.keys()

        ask_payload = client.post("/ask", json={"question": "Qu'est-ce que le RAG ?"}).json()
        assert {
            "question",
            "answer",
            "abstained",
            "sources",
            "model",
            "top_k",
            "min_relevance_score",
            "max_score",
        } <= ask_payload.keys()
        assert len(ask_payload["sources"]) == 1
        source_item = ask_payload["sources"][0]
        assert {
            "source_id",
            "chunk_id",
            "document_id",
            "title",
            "source",
            "source_name",
            "section",
            "chunk_index",
            "score",
            "excerpt",
            "cited",
        } <= source_item.keys()

        abstain_payload = client.post("/ask", json={"question": "Question hors corpus"}).json()
        assert abstain_payload["abstained"] is True
        assert abstain_payload["answer"] == ABSTENTION_MESSAGE
        assert abstain_payload["sources"] == []
        assert abstain_payload["max_score"] == pytest.approx(0.12)


@pytest.mark.parametrize(
    "bad_body",
    [
        {"question": "Question ?", "top_k": 0},
        {"question": "Question ?", "top_k": -1},
        {"question": "Question ?", "top_k": True},
        {"question": "Question ?", "min_relevance_score": -0.2},
        {"question": "Question ?", "min_relevance_score": 1.5},
        {"question": "Question ?", "min_relevance_score": True},
    ],
)
def test_ask_endpoint_rejects_invalid_numeric_parameters(bad_body: dict[str, Any]) -> None:
    pipeline = RagPipeline(FakeLLM("ok [S1]"), retriever_fn=lambda _q, _k: [make_chunk(0.8)])
    with TestClient(create_app(pipeline=pipeline)) as client:
        response = client.post("/ask", json=bad_body)
        assert response.status_code == 422
