
import json
from pathlib import Path

benchmark_path = Path("data/arxiv/reports/retrieval_benchmark.json")
dataset_path = Path("data/arxiv/processed/documents.jsonl")

with benchmark_path.open("r", encoding="utf-8") as file:
    benchmark = json.load(file)

# Questions déjà annotées : on récupère les résultats des autres.
pending_questions = {
    item["question_id"]: item
    for item in benchmark
    if not item["relevant_ids"]
}

wanted_ids = {
    arxiv_id
    for item in pending_questions.values()
    for arxiv_id in item["retrieved_ids"].split(";")
    if arxiv_id
}

articles = {}

with dataset_path.open("r", encoding="utf-8") as file:
    for line in file:
        article = json.loads(line)
        arxiv_id = article.get("metadata", {}).get("arxiv_id")

        if arxiv_id in wanted_ids:
            articles[arxiv_id] = article

for question_id, item in pending_questions.items():
    print("\n" + "=" * 80)
    print(question_id, "-", item["question"])
    print("=" * 80)

    for rank, arxiv_id in enumerate(
        item["retrieved_ids"].split(";"), start=1
    ):
        article = articles.get(arxiv_id)

        if not article:
            print(f"\n{rank}. Article introuvable : {arxiv_id}")
            continue

        print(f"\n--- Résultat {rank} ---")
        print("ArXiv ID :", arxiv_id)
        print("Titre :", article.get("title"))
        print("Catégories :", article.get("metadata", {}).get("categories"))
        print("Abstract :")
        print(article.get("content", "")[:1200])
