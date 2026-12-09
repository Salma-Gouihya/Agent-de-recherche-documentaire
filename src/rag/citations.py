"""Source citation construction, validation, and anti-hallucination filtering.

A valid citation links a claim to the retrieved ChromaDB chunk metadata; it ensures
traceability to the source passage but does not by itself guarantee factual truth.
"""

import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rag.config import ABSTENTION_MESSAGE, validate_relevance_threshold

_BRACKET_GROUP_RE = re.compile(r"\[([^\[\]]+)\]")
_SOURCE_TOKEN_RE = re.compile(r"^S(\d+)$")
_TAG_SPLIT_RE = re.compile(r"[,;]")


@dataclass(frozen=True)
class SourceCitation:
    """Traceable source reference built strictly from a retrieved Chroma chunk."""

    source_id: str
    chunk_id: str
    document_id: str
    title: str
    source: str
    source_name: str
    section: str | None
    chunk_index: int
    score: float
    excerpt: str
    cited: bool = False
    arxiv_id: str | None = None
    authors: str | None = None
    categories: str | None = None
    doi: str | None = None
    update_date: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _display_source_name(source: str) -> str:
    if source.startswith(("http://", "https://")):
        return source
    return Path(source).name or source


def _make_excerpt(text: str, max_chars: int = 320) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def extract_valid_score(passage: dict[str, Any]) -> float:
    """Extract and validate a finite numeric similarity score from a retrieved passage."""
    if "score" not in passage:
        raise ValueError("Retrieved passage is missing required 'score' field")
    raw_score = passage["score"]
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        raise ValueError(f"Retrieved passage score must be numeric; got {raw_score!r}")
    score = float(raw_score)
    if not math.isfinite(score):
        raise ValueError(f"Retrieved passage score must be finite (not NaN or Infinity); got {raw_score!r}")
    return score


def validate_passages_scores(passages: Sequence[dict[str, Any]]) -> list[float]:
    """Validate every passage score up front so non-finite values fail explicitly."""
    return [extract_valid_score(passage) for passage in passages]


def filter_relevant_passages(
    passages: Sequence[dict[str, Any]],
    min_score: float,
) -> list[dict[str, Any]]:
    """Keep only passages with finite scores meeting the relevance threshold."""
    threshold = validate_relevance_threshold(min_score)
    relevant: list[dict[str, Any]] = []
    for passage in passages:
        score = extract_valid_score(passage)
        if score >= threshold:
            relevant.append(passage)
    return relevant


def build_citations(passages: Sequence[dict[str, Any]]) -> list[SourceCitation]:
    """Create SourceCitation records directly from retrieved chunk metadata."""
    citations: list[SourceCitation] = []
    for index, passage in enumerate(passages, start=1):
        source_raw = str(passage["source"])
        score = extract_valid_score(passage)
        metadata = passage.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        citations.append(
            SourceCitation(
                source_id=f"S{index}",
                chunk_id=str(passage["chunk_id"]),
                document_id=str(passage["document_id"]),
                title=str(passage["title"]),
                source=source_raw,
                source_name=_display_source_name(source_raw),
                section=passage.get("section"),
                chunk_index=int(passage["chunk_index"]),
                score=score,
                excerpt=_make_excerpt(str(passage["text"])),
                cited=False,
                arxiv_id=metadata.get("arxiv_id"),
                authors=metadata.get("authors"),
                categories=metadata.get("categories"),
                doi=metadata.get("doi"),
                update_date=metadata.get("update_date"),
            )
        )
    return citations


def is_abstention_text(answer: str) -> bool:
    """Detect whether the LLM returned the exact abstention message."""
    normalized = " ".join(answer.strip().split())
    target = " ".join(ABSTENTION_MESSAGE.split())
    return normalized == target or normalized.casefold() == target.casefold()


def validate_and_align_citations(
    answer: str,
    available_citations: Sequence[SourceCitation],
) -> tuple[str, list[SourceCitation], list[str]]:
    """Verify bracketed source tags in the LLM output and strip invented tags.

    An informative response without at least one valid citation returns an empty
    aligned-sources list so the pipeline can treat it as insufficiently grounded.

    Returns:
        (cleaned_answer, aligned_sources, invalid_tags)
    """
    valid_ids = {citation.source_id for citation in available_citations}
    cited_valid_ids: list[str] = []
    invalid_tags: list[str] = []

    def _replace_bracket(match: re.Match[str]) -> str:
        inner = match.group(1)
        parts = [part.strip() for part in _TAG_SPLIT_RE.split(inner) if part.strip()]
        if not parts or not all(_SOURCE_TOKEN_RE.fullmatch(part) for part in parts):
            return match.group(0)
        kept: list[str] = []
        for token in parts:
            if token in valid_ids:
                if token not in cited_valid_ids:
                    cited_valid_ids.append(token)
                if token not in kept:
                    kept.append(token)
            elif token not in invalid_tags:
                invalid_tags.append(token)
        if not kept:
            return ""
        return "[" + ", ".join(kept) + "]"

    cleaned = _BRACKET_GROUP_RE.sub(_replace_bracket, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned).strip()

    if not cited_valid_ids:
        return cleaned, [], invalid_tags

    cited_set = set(cited_valid_ids)
    aligned = [
        SourceCitation(**{**citation.to_dict(), "cited": True})
        for citation in available_citations
        if citation.source_id in cited_set
    ]
    return cleaned, aligned, invalid_tags
