"""End-to-end RAG orchestration connecting retrieval, Gemini, citations, and abstention."""

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from rag.citations import (
    SourceCitation,
    build_citations,
    filter_relevant_passages,
    is_abstention_text,
    validate_and_align_citations,
    validate_passages_scores,
)
from rag.config import (
    ABSTENTION_MESSAGE,
    DEFAULT_MIN_RELEVANCE_SCORE,
    DEFAULT_TOP_K,
    validate_relevance_threshold,
    validate_top_k,
)
from rag.llm_client import TextGenerator
from rag.prompting import SYSTEM_INSTRUCTION, build_rag_prompt
from retrieval.retriever import EmptyQueryError, retrieve_documents

RetrieverFn = Callable[[str, int], list[dict[str, Any]]]


@dataclass(frozen=True)
class RagResponse:
    """Structured result returned by the RAG pipeline."""

    question: str
    answer: str
    abstained: bool
    sources: list[SourceCitation]
    model: str
    top_k: int
    min_relevance_score: float
    max_score: float | None
    rejected_citations: list[str]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["sources"] = [source.to_dict() for source in self.sources]
        return payload


class RagPipeline:
    """Coordinate semantic retrieval, relevance gating, Gemini generation, and citations."""

    def __init__(
        self,
        llm_client: TextGenerator,
        retriever_fn: RetrieverFn = retrieve_documents,
        *,
        default_top_k: int = DEFAULT_TOP_K,
        min_relevance_score: float = DEFAULT_MIN_RELEVANCE_SCORE,
    ) -> None:
        self.llm_client = llm_client
        self.retriever_fn = retriever_fn
        self.default_top_k = validate_top_k(default_top_k, "default_top_k")
        self.min_relevance_score = validate_relevance_threshold(
            min_relevance_score, "min_relevance_score"
        )

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_relevance_score: float | None = None,
    ) -> RagResponse:
        if not isinstance(question, str) or not question.strip():
            raise EmptyQueryError("question must be a non-empty string")
        resolved_top_k = validate_top_k(
            self.default_top_k if top_k is None else top_k, "top_k"
        )
        threshold = validate_relevance_threshold(
            self.min_relevance_score if min_relevance_score is None else min_relevance_score,
            "min_relevance_score",
        )

        cleaned_question = question.strip()
        passages: Sequence[dict[str, Any]] = self.retriever_fn(cleaned_question, resolved_top_k)
        scores = validate_passages_scores(passages)
        max_score = max(scores, default=None)
        relevant = filter_relevant_passages(passages, threshold)

        if not relevant:
            return RagResponse(
                question=cleaned_question,
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                sources=[],
                model=self.llm_client.model_name,
                top_k=resolved_top_k,
                min_relevance_score=threshold,
                max_score=max_score,
                rejected_citations=[],
            )

        prompt = build_rag_prompt(cleaned_question, relevant)
        raw_answer = self.llm_client.generate(prompt, system_instruction=SYSTEM_INSTRUCTION)

        if is_abstention_text(raw_answer):
            return RagResponse(
                question=cleaned_question,
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                sources=[],
                model=self.llm_client.model_name,
                top_k=resolved_top_k,
                min_relevance_score=threshold,
                max_score=max_score,
                rejected_citations=[],
            )

        available_citations = build_citations(relevant)
        cleaned_answer, aligned_sources, invalid_tags = validate_and_align_citations(
            raw_answer, available_citations
        )

        # Abstain if the response is empty or lacks at least one valid grounded citation.
        if not cleaned_answer or not aligned_sources or is_abstention_text(cleaned_answer):
            return RagResponse(
                question=cleaned_question,
                answer=ABSTENTION_MESSAGE,
                abstained=True,
                sources=[],
                model=self.llm_client.model_name,
                top_k=resolved_top_k,
                min_relevance_score=threshold,
                max_score=max_score,
                rejected_citations=invalid_tags,
            )

        return RagResponse(
            question=cleaned_question,
            answer=cleaned_answer,
            abstained=False,
            sources=aligned_sources,
            model=self.llm_client.model_name,
            top_k=resolved_top_k,
            min_relevance_score=threshold,
            max_score=max_score,
            rejected_citations=invalid_tags,
        )
