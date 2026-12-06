"""Compare chunk configurations and sentence-transformer retrieval quality."""

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Sequence

from processing.chunker import (
    DEFAULT_CONFIGS,
    DEFAULT_INPUT,
    Chunk,
    ChunkConfig,
    chunk_documents,
    load_documents,
    save_chunks,
)
from processing.embeddings import (
    DEFAULT_MODELS,
    ModelLoader,
    RetrievalQuestion,
    evaluate_retrieval,
    generate_embeddings,
    load_model,
)

DEFAULT_QUESTIONS = Path("data") / "evaluation" / "questions.json"
DEFAULT_REPORT = Path("reports") / "embedding_benchmark.json"
DEFAULT_MARKDOWN_REPORT = Path("reports") / "embedding_comparison.md"
DEFAULT_CHUNKS = Path("data") / "processed" / "chunks.json"


def load_questions(path: str | Path) -> list[RetrievalQuestion]:
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            records = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read labeled questions from {path}: {exc}") from exc
    if not isinstance(records, list) or not records:
        raise ValueError(f"Expected a non-empty JSON list of labeled questions in {path}")

    questions = []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("question"), str):
            raise ValueError(f"Question record {index} must contain a question string")
        relevant = record.get("relevant_document_ids")
        if not isinstance(relevant, list) or not relevant or not all(isinstance(item, str) for item in relevant):
            raise ValueError(f"Question record {index} must contain relevant_document_ids")
        language = record.get("language")
        if language is not None and not isinstance(language, str):
            raise ValueError(f"Question record {index} language must be a string")
        questions.append(RetrievalQuestion(record["question"], frozenset(relevant), language))
    return questions


def compare_models_and_chunks(
    documents: Sequence[dict[str, Any]],
    questions: Sequence[RetrievalQuestion],
    model_names: Sequence[str] = DEFAULT_MODELS,
    configs: Sequence[ChunkConfig] | None = None,
    device: str = "cpu",
    batch_size: int = 32,
    cache_folder: str | None = None,
    local_files_only: bool = False,
    model_loader: ModelLoader = load_model,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], str, list[Chunk]]:
    """Measure each model/config pair, loading each model only once."""
    if not documents:
        raise ValueError("The processed corpus is empty")
    if not questions:
        raise ValueError("At least one labeled question is required")
    corpus_document_ids = {str(document.get("document_id", "")) for document in documents}
    for question in questions:
        missing_ids = question.relevant_document_ids - corpus_document_ids
        if missing_ids:
            raise ValueError(
                f"Question {question.question!r} references documents absent from the corpus: "
                f"{', '.join(sorted(missing_ids))}"
            )
    selected_configs = list(configs or [ChunkConfig(size, overlap) for size, overlap in DEFAULT_CONFIGS])
    if not selected_configs or not model_names:
        raise ValueError("At least one model and one chunk configuration are required")

    results: list[dict[str, Any]] = []
    best_result: dict[str, Any] | None = None
    best_model_name: str | None = None
    best_chunks: list[Chunk] | None = None
    for model_name in model_names:
        model_started = time.perf_counter()
        model = model_loader(
            model_name,
            device=device,
            cache_folder=cache_folder,
            local_files_only=local_files_only,
        )
        model_load_seconds = time.perf_counter() - model_started
        try:
            query_started = time.perf_counter()
            query_vectors = generate_embeddings(
                [question.question for question in questions], model=model, batch_size=batch_size
            )
            query_embedding_seconds = time.perf_counter() - query_started
            for config in selected_configs:
                chunks = chunk_documents(documents, config)
                if not chunks:
                    raise ValueError(f"The corpus produced no text chunks for {config}")
                texts = [chunk.text for chunk in chunks]
                started = time.perf_counter()
                vectors = generate_embeddings(texts, model=model, batch_size=batch_size)
                elapsed = time.perf_counter() - started
                metrics = evaluate_retrieval(
                    questions,
                    [chunk.document_id for chunk in chunks],
                    vectors,
                    query_vectors,
                    top_k=top_k,
                )
                language_metrics = {}
                languages = sorted({question.language for question in questions if question.language})
                for language in languages:
                    language_indexes = [
                        index for index, question in enumerate(questions)
                        if question.language == language
                    ]
                    language_questions = [questions[index] for index in language_indexes]
                    language_vectors = query_vectors[language_indexes]
                    language_metrics[language] = evaluate_retrieval(
                        language_questions,
                        [chunk.document_id for chunk in chunks],
                        vectors,
                        language_vectors,
                        top_k=top_k,
                    )
                result = {
                    "model": model_name,
                    "language_profile": (
                        "multilingual" if "multilingual" in model_name.casefold()
                        else "English-focused" if "all-minilm" in model_name.casefold()
                        else "unspecified"
                    ),
                    "languages_evaluated": languages,
                    "chunk_size": config.chunk_size,
                    "overlap": config.overlap,
                    "chunk_count": len(chunks),
                    "embedding_dimension": int(vectors.shape[1]),
                    "model_load_seconds": model_load_seconds,
                    "query_embedding_seconds": query_embedding_seconds,
                    "embedding_seconds": elapsed,
                    "total_embedding_seconds": query_embedding_seconds + elapsed,
                    "chunks_per_second": len(chunks) / elapsed if elapsed > 0 else None,
                    "device": device,
                    "top_k": top_k,
                    "question_count": len(questions),
                    "language_metrics": language_metrics,
                    **metrics,
                }
                results.append(result)
                if best_result is None or (
                    result[f"recall_at_{top_k}"],
                    result["mrr"],
                    result["chunks_per_second"] or 0,
                ) > (
                    best_result[f"recall_at_{top_k}"],
                    best_result["mrr"],
                    best_result["chunks_per_second"] or 0,
                ):
                    best_result = result
                    best_model_name = model_name
                    best_chunks = chunks
                del vectors, chunks
        finally:
            del model
            gc.collect()

    if best_result is None or best_model_name is None or best_chunks is None:
        raise RuntimeError("The benchmark completed without producing a comparison result")
    return results, best_model_name, best_chunks


def save_report(
    results: Sequence[dict[str, Any]],
    selected_model: str,
    selected_chunks: Sequence[Chunk],
    report_path: str | Path,
) -> Path:
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "selection_policy": "highest Recall@k, then MRR, then chunks per second",
        "selected_model": selected_model,
        "selected_chunk_size": selected_chunks[0].chunk_size if selected_chunks else None,
        "selected_overlap": selected_chunks[0].overlap if selected_chunks else None,
        "results": list(results),
    }
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination


def save_markdown_report(
    results: Sequence[dict[str, Any]],
    selected_model: str,
    selected_chunks: Sequence[Chunk],
    report_path: str | Path = DEFAULT_MARKDOWN_REPORT,
) -> Path:
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    chunk_size = selected_chunks[0].chunk_size if selected_chunks else "n/a"
    overlap = selected_chunks[0].overlap if selected_chunks else "n/a"
    top_k = results[0]["top_k"] if results else 5
    lines = [
        "# Comparaison des embeddings et du chunking",
        "",
        f"Configuration retenue : **{selected_model}**, chunks de **{chunk_size} caractères** "
        f"(overlap **{overlap}**).",
        "",
        "La sélection maximise Recall@5, puis MRR, puis le débit d'encodage. "
        "Les temps de recherche sont mesurés séparément du temps de génération des embeddings.",
        "",
        f"| Modèle | Profil | Chunk / overlap | Dimensions | Recall@{top_k} | MRR | Chargement (s) | Encodage requêtes (s) | Encodage chunks (s) | Recherche (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            "| {model} | {profile} | {size}/{overlap} | {dimension} | {recall:.4f} | {mrr:.4f} "
            "| {model_load:.4f} | {queries:.4f} | {embedding:.4f} | {search:.6f} |".format(
                model=result["model"],
                profile=result["language_profile"],
                size=result["chunk_size"],
                overlap=result["overlap"],
                dimension=result["embedding_dimension"],
                recall=result[f"recall_at_{top_k}"],
                mrr=result["mrr"],
                model_load=result["model_load_seconds"],
                queries=result["query_embedding_seconds"],
                embedding=result["embedding_seconds"],
                search=result["search_seconds"],
            )
        )
    languages = sorted({language for result in results for language in result["languages_evaluated"]})
    if languages:
        lines.extend(["", "## Scores par langue", ""])
        for language in languages:
            lines.extend([f"### {language}", "", f"| Modèle | Chunk / overlap | Recall@{top_k} | MRR |", "|---|---:|---:|---:|"])
            for result in results:
                metrics = result["language_metrics"].get(language)
                if metrics:
                    lines.append(
                        f"| {result['model']} | {result['chunk_size']}/{result['overlap']} "
                        f"| {metrics[f'recall_at_{top_k}']:.4f} | {metrics['mrr']:.4f} |"
                    )
            lines.append("")
    lines.extend(
        [
            "## Limites",
            "",
            f"Le jeu d'évaluation contient {results[0]['question_count'] if results else 0} question(s). "
            "Le corpus de démonstration est petit; les scores sont indicatifs "
            "et ne permettent pas de conclure à une performance générale. Une seule passe CPU a été "
            "mesurée. Le chargement du premier modèle inclut l'initialisation à froid du backend et "
            "n'est donc pas directement comparable au second. La recherche est une comparaison cosinus "
            "exacte sur tous les chunks, sans index vectoriel.",
            "",
        ]
    )
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark embedding models and chunk sizes.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--chunks-output", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--markdown-report", type=Path, default=DEFAULT_MARKDOWN_REPORT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cache-folder", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    documents = load_documents(args.input)
    questions = load_questions(args.questions)
    results, model_name, chunks = compare_models_and_chunks(
        documents,
        questions,
        device=args.device,
        batch_size=args.batch_size,
        cache_folder=str(args.cache_folder) if args.cache_folder else None,
        local_files_only=args.local_files_only,
        top_k=args.top_k,
    )
    save_chunks(chunks, args.chunks_output)
    save_report(results, model_name, chunks, args.report)
    save_markdown_report(results, model_name, chunks, args.markdown_report)
    print(f"Selected {model_name}; saved {len(chunks)} chunks to {args.chunks_output}")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
