"""Configuration and settings loading for the RAG generation layer."""

import math
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from retrieval.config import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DB_PATH,
    DEFAULT_DEVICE,
    DEFAULT_EMBEDDING_MODEL,
)

ABSTENTION_MESSAGE = "Je ne trouve pas cette information dans les documents fournis."
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TOP_K = 3
# Empirically calibrated on data/evaluation/questions.json + out-of-corpus probes:
# annotated in-corpus scores >= 0.5177, natural in-corpus >= 0.3705, out-of-corpus <= 0.3344.
DEFAULT_MIN_RELEVANCE_SCORE = 0.35


def validate_top_k(value: int, name: str = "top_k") -> int:
    """Validate that top_k is a strictly positive integer (excluding booleans)."""
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def validate_relevance_threshold(value: float, name: str = "min_relevance_score") -> float:
    """Validate that a relevance threshold is a finite number within [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number between 0.0 and 1.0")
    numeric = float(value)
    if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
        raise ValueError(f"{name} must be a finite number between 0.0 and 1.0")
    return numeric


@dataclass(frozen=True)
class RagSettings:
    """Runtime configuration loaded from environment variables and defaults."""

    gemini_api_key: str | None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    top_k: int = DEFAULT_TOP_K
    min_relevance_score: float = DEFAULT_MIN_RELEVANCE_SCORE
    db_path: Path = DEFAULT_DB_PATH
    collection_name: str = DEFAULT_COLLECTION_NAME
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    device: str = DEFAULT_DEVICE
    local_files_only: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.gemini_model, str) or not self.gemini_model.strip():
            raise ValueError("gemini_model must be a non-empty string")
        validate_top_k(self.top_k, "top_k")
        validate_relevance_threshold(self.min_relevance_score, "min_relevance_score")

    def __repr__(self) -> str:
        masked = "***" if self.gemini_api_key else None
        return (
            f"RagSettings(gemini_api_key={masked!r}, gemini_model={self.gemini_model!r}, "
            f"top_k={self.top_k}, min_relevance_score={self.min_relevance_score}, "
            f"db_path={self.db_path!r}, collection_name={self.collection_name!r})"
        )


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int, name: str) -> int:
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return parsed


def _parse_score(value: str | None, default: float, name: str) -> float:
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a finite float between 0.0 and 1.0") from exc
    return validate_relevance_threshold(parsed, name)


def load_rag_settings(env_file: str | Path | None = None) -> RagSettings:
    """Load RAG settings from .env (if present) and environment variables."""
    if env_file is not None:
        load_dotenv(dotenv_path=Path(env_file), override=False)
    else:
        load_dotenv(override=False)

    api_key = os.getenv("GEMINI_API_KEY")
    cleaned_key = api_key.strip() if api_key and api_key.strip() else None
    model = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL

    return RagSettings(
        gemini_api_key=cleaned_key,
        gemini_model=model,
        top_k=_parse_int(os.getenv("RAG_TOP_K"), DEFAULT_TOP_K, "RAG_TOP_K"),
        min_relevance_score=_parse_score(
            os.getenv("RAG_MIN_RELEVANCE_SCORE"),
            DEFAULT_MIN_RELEVANCE_SCORE,
            "RAG_MIN_RELEVANCE_SCORE",
        ),
        db_path=Path(os.getenv("RETRIEVAL_DB_PATH") or DEFAULT_DB_PATH),
        collection_name=(os.getenv("RETRIEVAL_COLLECTION") or DEFAULT_COLLECTION_NAME).strip()
        or DEFAULT_COLLECTION_NAME,
        embedding_model=(os.getenv("RETRIEVAL_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip()
        or DEFAULT_EMBEDDING_MODEL,
        device=(os.getenv("RETRIEVAL_DEVICE") or DEFAULT_DEVICE).strip() or DEFAULT_DEVICE,
        local_files_only=_parse_bool(os.getenv("RETRIEVAL_LOCAL_FILES_ONLY"), default=False),
    )
