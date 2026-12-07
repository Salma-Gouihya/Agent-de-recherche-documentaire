"""FastAPI application coordinating semantic retrieval and Gemini generation."""

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request, status

from api.schemas import AskRequest, AskResponse, HealthResponse, SourceItem
from processing.embeddings import EmbeddingError
from rag.config import RagSettings, load_rag_settings
from rag.llm_client import (
    EmptyLLMResponseError,
    GeminiClient,
    LLMApiError,
    LLMConfigurationError,
    LLMError,
    LLMNetworkError,
)
from rag.pipeline import RagPipeline
from retrieval.retriever import (
    EmptyQueryError,
    RetrievalConfigurationError,
    RetrievalError,
    close_retriever,
    initialize_retriever,
    retrieve_documents,
)
from retrieval.vector_store import VectorStoreError


def create_app(
    *,
    pipeline: RagPipeline | None = None,
    settings: RagSettings | None = None,
) -> FastAPI:
    """Build the FastAPI service; accepts an optional pre-built pipeline for testing."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if pipeline is not None:
            application.state.pipeline = pipeline
            application.state.settings = settings or load_rag_settings()
            application.state.retriever_ready = True
            application.state.llm_configured = True
            application.state.startup_error = None
            yield
            return

        resolved_settings = settings or load_rag_settings()
        application.state.settings = resolved_settings
        application.state.pipeline = None
        application.state.retriever_ready = False
        application.state.llm_configured = False
        errors: list[str] = []

        retriever_initialized = False
        try:
            initialize_retriever(
                db_path=resolved_settings.db_path,
                collection_name=resolved_settings.collection_name,
                model_name=resolved_settings.embedding_model,
                device=resolved_settings.device,
                local_files_only=resolved_settings.local_files_only,
            )
            application.state.retriever_ready = True
            retriever_initialized = True
        except (RetrievalConfigurationError, RetrievalError, EmbeddingError, VectorStoreError) as exc:
            errors.append(f"Retriever indisponible : {exc}")

        llm_client: GeminiClient | None = None
        try:
            llm_client = GeminiClient(
                api_key=resolved_settings.gemini_api_key,
                model_name=resolved_settings.gemini_model,
            )
            application.state.llm_configured = True
        except LLMConfigurationError as exc:
            errors.append(f"LLM non configuré : {exc}")

        if application.state.retriever_ready and llm_client is not None:
            application.state.pipeline = RagPipeline(
                llm_client=llm_client,
                retriever_fn=retrieve_documents,
                default_top_k=resolved_settings.top_k,
                min_relevance_score=resolved_settings.min_relevance_score,
            )
        application.state.startup_error = " | ".join(errors) if errors else None

        try:
            yield
        finally:
            if retriever_initialized:
                close_retriever()

    application = FastAPI(
        title="Agent de recherche documentaire (RAG)",
        description="API FastAPI reliant la recherche vectorielle ChromaDB et Gemini.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        state_settings: RagSettings = request.app.state.settings
        retriever_ready = bool(getattr(request.app.state, "retriever_ready", False))
        llm_configured = bool(getattr(request.app.state, "llm_configured", False))
        startup_error = getattr(request.app.state, "startup_error", None)
        ready = retriever_ready and llm_configured and getattr(request.app.state, "pipeline", None) is not None
        return HealthResponse(
            status="ok" if ready else "degraded",
            retriever_ready=retriever_ready,
            llm_configured=llm_configured,
            model=state_settings.gemini_model,
            collection_name=state_settings.collection_name,
            min_relevance_score=state_settings.min_relevance_score,
            detail=startup_error,
        )

    @application.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest, request: Request) -> AskResponse:
        active_pipeline: RagPipeline | None = getattr(request.app.state, "pipeline", None)
        if active_pipeline is None:
            detail = getattr(request.app.state, "startup_error", None) or (
                "Le pipeline RAG n'est pas initialisé."
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=detail,
            )

        try:
            result = active_pipeline.ask(
                payload.question,
                top_k=payload.top_k,
                min_relevance_score=payload.min_relevance_score,
            )
        except (EmptyQueryError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        except (RetrievalConfigurationError, LLMConfigurationError) as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except (EmptyLLMResponseError, LLMNetworkError, LLMApiError, LLMError) as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc
        except (RetrievalError, VectorStoreError, EmbeddingError) as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            ) from exc

        return AskResponse(
            question=result.question,
            answer=result.answer,
            abstained=result.abstained,
            sources=[SourceItem(**source.to_dict()) for source in result.sources],
            model=result.model,
            top_k=result.top_k,
            min_relevance_score=result.min_relevance_score,
            max_score=result.max_score,
        )

    return application


app = create_app()
