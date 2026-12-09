"""Pydantic request and response contracts for the RAG FastAPI service."""

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """Service health and configuration summary (never contains secrets)."""

    status: str
    retriever_ready: bool
    llm_configured: bool
    model: str
    collection_name: str
    min_relevance_score: float
    detail: str | None = None


class AskRequest(BaseModel):
    """User question payload submitted to POST /ask."""

    question: str = Field(..., min_length=1, description="Question en langage naturel")
    top_k: int = Field(default=3, ge=1, le=20, description="Nombre de passages à récupérer")
    min_relevance_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Seuil minimal de similarité cosinus pour considérer un passage pertinent",
    )

    @field_validator("question")
    @classmethod
    def validate_non_empty_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("La question ne peut pas être vide.")
        return cleaned

    @field_validator("top_k", mode="before")
    @classmethod
    def reject_boolean_top_k(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("top_k doit être un entier positif, pas un booléen.")
        return value

    @field_validator("min_relevance_score", mode="before")
    @classmethod
    def reject_boolean_threshold(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("min_relevance_score doit être un nombre entre 0.0 et 1.0.")
        return value


class SourceItem(BaseModel):
    """Traceable source metadata and excerpt returned alongside an answer."""

    source_id: str
    chunk_id: str
    document_id: str
    title: str
    source: str
    source_name: str
    section: str | None = None
    chunk_index: int
    score: float
    excerpt: str
    cited: bool = False
    arxiv_id: str | None = None
    authors: str | None = None
    categories: str | None = None
    doi: str | None = None
    update_date: str | None = None


class AskResponse(BaseModel):
    """Structured RAG response returned by POST /ask."""

    question: str
    answer: str
    abstained: bool
    sources: list[SourceItem]
    model: str
    top_k: int
    min_relevance_score: float
    max_score: float | None = None
