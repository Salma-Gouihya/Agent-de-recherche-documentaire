import argparse
import json
import random
from collections import Counter
from pathlib import Path

TARGET_CATEGORIES = {"cs.AI", "cs.LG", "cs.CL", "cs.IR", "stat.ML"}

DEFAULT_INPUT = Path("data/arxiv-metadata-oai-snapshot.json")
DEFAULT_OUTPUT = Path("data/arxiv/processed/documents.jsonl")
DEFAULT_REPORT = Path("data/arxiv/reports/extraction_report.json")


def extract_dataset(
    input_path: Path,
    output_path: Path,
    report_path: Path,
    sample_size: int = 10_000,
    seed: int = 42,
) -> None:
    if output_path.exists() or report_path.exists():
        raise FileExistsError(
            "Un fichier de sortie existe déjà. "
            "Déplacez-le ou choisissez d'autres chemins."
        )

    rng = random.Random(seed)
    reservoir = []

    total_lines = 0
    invalid_lines = 0
    category_matches = 0
    eligible_articles = 0
    missing_abstract = 0
    selected_categories = Counter()

    with input_path.open("r", encoding="utf-8") as source_file:
        for line in source_file:
            total_lines += 1

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                invalid_lines += 1
                continue

            categories_raw = record.get("categories", "")
            categories = set(str(categories_raw).split())

            matching_categories = categories & TARGET_CATEGORIES
            if not matching_categories:
                continue

            category_matches += 1

            arxiv_id = str(record.get("id", "")).strip()
            title = str(record.get("title", "")).strip()
            abstract = str(record.get("abstract", "")).strip()

            if not abstract:
                missing_abstract += 1
                continue

            if not arxiv_id or not title:
                continue

            authors = str(record.get("authors", "")).strip()
            doi_raw = record.get("doi")
            doi = str(doi_raw).strip() if doi_raw else None
            update_date = str(record.get("update_date", "")).strip()

            document = {
                "document_id": f"arxiv:{arxiv_id}",
                "title": title,
                "content": abstract,
                "source": f"https://arxiv.org/abs/{arxiv_id}",
                "section": "Abstract",
                "metadata": {
                    "arxiv_id": arxiv_id,
                    "authors": authors,
                    "categories": " ".join(sorted(categories)),
                    "doi": doi,
                    "update_date": update_date,
                },
            }

            eligible_articles += 1

            if len(reservoir) < sample_size:
                reservoir.append(document)
            else:
                position = rng.randrange(eligible_articles)
                if position < sample_size:
                    reservoir[position] = document

    if not reservoir:
        raise RuntimeError("Aucun article exploitable trouvé.")

    reservoir.sort(key=lambda item: item["metadata"]["arxiv_id"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as output_file:
        for document in reservoir:
            output_file.write(
                json.dumps(document, ensure_ascii=False) + "\n"
            )
            categories = set(
                document["metadata"]["categories"].split()
            )
            selected_categories.update(categories & TARGET_CATEGORIES)

    report = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "total_lines_read": total_lines,
        "invalid_json_lines": invalid_lines,
        "articles_matching_categories": category_matches,
        "articles_without_abstract": missing_abstract,
        "eligible_articles": eligible_articles,
        "selected_articles": len(reservoir),
        "sample_size_requested": sample_size,
        "random_seed": seed,
        "target_categories": sorted(TARGET_CATEGORIES),
        "selected_category_counts": dict(selected_categories),
    }

    with report_path.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2, ensure_ascii=False)

    print("Extraction terminée.")
    print(f"Lignes lues : {total_lines}")
    print(f"Lignes JSON invalides : {invalid_lines}")
    print(f"Articles correspondant aux catégories : {category_matches}")
    print(f"Articles exploitables : {eligible_articles}")
    print(f"Articles sélectionnés : {len(reservoir)}")
    print(f"Dataset : {output_path}")
    print(f"Rapport : {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extraction reproductible d'un échantillon arXiv."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--sample-size", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.sample_size <= 0:
        parser.error("--sample-size doit être supérieur à zéro.")

    extract_dataset(
        args.input,
        args.output,
        args.report,
        args.sample_size,
        args.seed,
    )


if __name__ == "__main__":
    main()
