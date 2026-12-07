"""RAG generation, Gemini client, citation alignment, and abstention module."""

from rag.citations import (
    SourceCitation,
    build_citations,
    extract_valid_score,
    validate_and_align_citations,
    validate_passages_scores,
)
from rag.config import (
    ABSTENTION_MESSAGE,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MIN_RELEVANCE_SCORE,
    DEFAULT_TOP_K,
    RagSettings,
    load_rag_settings,
    validate_relevance_threshold,
    validate_top_k,
)
from rag.llm_client import (
    EmptyLLMResponseError,
    GeminiClient,
    LLMApiError,
    LLMConfigurationError,
    LLMError,
    LLMNetworkError,
    TextGenerator,
)
from rag.pipeline import RagPipeline, RagResponse
from rag.prompting import SYSTEM_INSTRUCTION, build_rag_prompt, format_context

__all__ = [
    "ABSTENTION_MESSAGE",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_MIN_RELEVANCE_SCORE",
    "DEFAULT_TOP_K",
    "EmptyLLMResponseError",
    "GeminiClient",
    "LLMApiError",
    "LLMConfigurationError",
    "LLMError",
    "LLMNetworkError",
    "RagPipeline",
    "RagResponse",
    "RagSettings",
    "SourceCitation",
    "SYSTEM_INSTRUCTION",
    "TextGenerator",
    "build_citations",
    "build_rag_prompt",
    "extract_valid_score",
    "format_context",
    "load_rag_settings",
    "validate_and_align_citations",
    "validate_passages_scores",
    "validate_relevance_threshold",
    "validate_top_k",
]
