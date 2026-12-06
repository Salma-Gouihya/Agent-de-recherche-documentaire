"""Evaluate real Chroma retrieval against the annotated Sprint 2 questions."""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Sequence

from retrieval.config import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DB_PATH,
    DEFAULT_DEVICE,
    DEFAULT_EMBEDDING_MODEL,
)
from processing.embeddings import EmbeddingError
from retrieval.retriever import RetrievalError, Retriever
from retrieval.vector_store import VectorStore, VectorStoreError

logger = logging.getLogger(__name__)
DEFAULT_QUESTIONS_PATH = Path("data") / "evaluation" / "questions.json"
DEFAULT_REPORT_PATH = Path("reports") / "retrieval_evaluation.md"


def load_questions(path: str | Path = DEFAULT_QUESTIONS_PATH) -> list[dict[str, Any]]:
    try:
        questions = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Unable to read evaluation questions from {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid evaluation question JSON in {path}: {exc}") from exc
    if not isinstance(questions, list) or not questions:
        raise ValueError("The evaluation question file must contain a non-empty JSON list.")

    for index, question in enumerate(questions):
        if not isinstance(question, dict) or not isinstance(question.get("question"), str):
            raise ValueError(f"Question {index} must contain a question string.")
        relevant = question.get("relevant_document_ids")
        if not isinstance(relevant, list) or not relevant or not all(isinstance(item, str) for item in relevant):
            raise ValueError(f"Question {index} must have relevant_document_ids.")
    return questions


def evaluate_questions(
    questions: Sequence[dict[str, Any]],
    retriever: Retriever,
    top_k: int = 3,
) -> dict[str, Any]:
    if not questions:
        raise ValueError("At least one annotated question is required.")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    retriever.warm_up()
    rows = []
    recalls = []
    reciprocal_ranks = []
    language_metrics: dict[str, dict[str, list[float]]] = {}
    for item in questions:
        question = item["question"]
        relevant_ids = set(item["relevant_document_ids"])
        started = time.perf_counter()
        results = retriever.retrieve(question, top_k=top_k)
        search_seconds = time.perf_counter() - started
        ranked_ids = [result["document_id"] for result in results]
        found = set(ranked_ids) & relevant_ids
        recall = len(found) / len(relevant_ids)
        first_relevant_rank = next(
            (rank for rank, document_id in enumerate(ranked_ids, start=1) if document_id in relevant_ids),
            None,
        )
        reciprocal_rank = 0.0 if first_relevant_rank is None else 1.0 / first_relevant_rank
        recalls.append(recall)
        reciprocal_ranks.append(reciprocal_rank)
        language = item.get("language")
        if isinstance(language, str) and language:
            metrics = language_metrics.setdefault(language, {"recalls": [], "reciprocal_ranks": []})
            metrics["recalls"].append(recall)
            metrics["reciprocal_ranks"].append(reciprocal_rank)

        rows.append(
            {
                "question": question,
                "language": language,
                "relevant_document_ids": sorted(relevant_ids),
                "recall_at_k": recall,
                "first_relevant_rank": first_relevant_rank,
                "reciprocal_rank": reciprocal_rank,
                "search_seconds": search_seconds,
                "results": [
                    {
                        **result,
                        "text": result["text"][:500],
                    }
                    for result in results
                ],
            }
        )

    return {
        "top_k": top_k,
        "question_count": len(questions),
        f"recall_at_{top_k}": sum(recalls) / len(recalls),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "search_seconds_total": sum(row["search_seconds"] for row in rows),
        "language_metrics": {
            language: {
                f"recall_at_{top_k}": sum(metrics["recalls"]) / len(metrics["recalls"]),
                "mrr": sum(metrics["reciprocal_ranks"]) / len(metrics["reciprocal_ranks"]),
                "question_count": len(metrics["recalls"]),
            }
            for language, metrics in language_metrics.items()
        },
        "questions": rows,
    }


def save_markdown_report(
    evaluation: dict[str, Any],
    model_name: str,
    collection_name: str,
    chunk_count: int,
    path: str | Path = DEFAULT_REPORT_PATH,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    top_k = evaluation["top_k"]
    lines = [
        "# Évaluation réelle du retrieval",
        "",
        f"- Modèle d'embeddings : `{model_name}`",
        f"- Collection ChromaDB : `{collection_name}`",
        f"- Chunks indexés : {chunk_count}",
        f"- Questions annotées : {evaluation['question_count']}",
        f"- Recall@{top_k} : {evaluation[f'recall_at_{top_k}']:.4f}",
        f"- MRR : {evaluation['mrr']:.4f}",
        f"- Temps total des recherches : {evaluation['search_seconds_total']:.6f} s",
        "",
        "Le score retourné par le retrieval est une similarité cosinus calculée comme "
        "`1 - distance` ChromaDB avec l'espace `cosine`. Ce score n'est pas une probabilité.",
        "",
    ]
    if evaluation["language_metrics"]:
        lines.extend(["## Résultats par langue", ""])
        for language, metrics in sorted(evaluation["language_metrics"].items()):
            lines.append(
                f"- **{language}** ({metrics['question_count']} questions) : "
                f"Recall@{top_k} {metrics[f'recall_at_{top_k}']:.4f}, MRR {metrics['mrr']:.4f}."
            )
        lines.append("")

    lines.extend(["## Résultats par question", ""])
    for index, row in enumerate(evaluation["questions"], start=1):
        language = f" ({row['language']})" if row["language"] else ""
        rank = row["first_relevant_rank"] if row["first_relevant_rank"] is not None else "absent du top-k"
        lines.extend(
            [
                f"### {index}. {row['question']}{language}",
                "",
                f"- Documents pertinents annotés : `{', '.join(row['relevant_document_ids'])}`",
                f"- Premier pertinent : rang {rank}; Recall@{top_k} = {row['recall_at_k']:.4f}",
                f"- Temps recherche : {row['search_seconds']:.6f} s",
                "",
            ]
        )
        if not row["results"]:
            lines.extend(["Aucun résultat retourné.", ""])
            continue
        lines.extend(
            [
                "| Rang | Pertinent | Titre | Document | Source | Section | Score | Passage retourné |",
                "|---:|:---:|---|---|---|---|---:|---|",
            ]
        )
        for result_rank, result in enumerate(row["results"], start=1):
            relevant = "oui" if result["document_id"] in row["relevant_document_ids"] else "non"
            excerpt = " ".join(result["text"].split()).replace("|", "\\|")
            lines.append(
                f"| {result_rank} | {relevant} | {result['title']} | `{result['document_id']}` "
                f"| `{result['source']}` | {result['section'] or ''} | {result['score']:.4f} | {excerpt} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Limites",
            "",
            "Les scores portent sur un petit corpus de démonstration et dix annotations manuelles. "
            "Ils vérifient le fonctionnement de bout en bout, mais ne permettent pas d'extrapoler "
            "la qualité du retrieval à un corpus académique plus large.",
            "",
        ]
    )
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Chroma retrieval on annotated questions.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--cache-folder", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    store = VectorStore(args.db_path, args.collection)
    try:
        if store.count == 0:
            raise ValueError("The Chroma collection is empty; run `python -m retrieval.indexer` first.")
        retriever = Retriever(
            store,
            model_name=args.model,
            device=args.device,
            cache_folder=str(args.cache_folder) if args.cache_folder else None,
            local_files_only=args.local_files_only,
        )
        evaluation = evaluate_questions(load_questions(args.questions), retriever, args.top_k)
        save_markdown_report(evaluation, args.model, args.collection, store.count, args.output)
        print(
            f"Recall@{args.top_k}={evaluation[f'recall_at_{args.top_k}']:.4f}; "
            f"MRR={evaluation['mrr']:.4f}; questions={evaluation['question_count']}; "
            f"report={args.output}"
        )
        return 0
    except (ValueError, OSError, EmbeddingError, RetrievalError, VectorStoreError) as exc:
        logger.error("Retrieval evaluation failed: %s", exc)
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
