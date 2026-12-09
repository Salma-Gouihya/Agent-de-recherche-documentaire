
import csv
import json
from pathlib import Path

from retrieval.retriever import initialize_retriever


DB_PATH = "vector_db"
COLLECTION = "arxiv_chunks"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

TOP_K = 5

# Articles pertinents connus, identifiés lors des tests manuels.
# Ces références constituent un premier jeu de validation provisoire.
QUESTIONS = [
    {
        "id": "Q01",
        "language": "en",
        "question": "How can artificial intelligence improve machine learning?",
        "relevant_ids": ["1511.01987", "1701.03868", "1610.08251"],
    },
    {
        "id": "Q02",
        "language": "fr",
        "question": "Quelles méthodes permettent de réduire les biais et d'améliorer l'équité des algorithmes de machine learning ?",
        "relevant_ids": ["1601.05764"],
    },
    {
        "id": "Q03",
        "language": "fr",
        "question": "Comment les modèles de deep learning peuvent-ils améliorer la reconnaissance automatique des images ?",
        "relevant_ids": [
            "1611.03718",
            "1505.00308",
            "1511.05175",
            "1512.05246",
        ],
    },
    {
        "id": "Q04",
        "language": "en",
        "question": "How can deep learning improve image classification?",
        "relevant_ids": [
            "1512.05246",
            "1505.00308",
            "1312.5242",
            "1401.5535",
        ],
    },
    {
        "id": "Q05",
        "language": "en",
        "question": "What techniques are used for natural language processing?",
        "relevant_ids": [
            "1403.6381",
            "1307.5393",
            "1510.00726",
            "0911.0894",
            "1206.0042",
        ],
    },
    {
        "id": "Q06",
        "language": "fr",
        "question": "Comment fonctionne l'apprentissage par transfert en intelligence artificielle ?",
        "relevant_ids": [
            "1605.08512",
        ],
    },
    {
        "id": "Q07",
        "language": "en",
        "question": "How can machine learning detect anomalies in data?",
        "relevant_ids": [
            "1611.03898",
            "1112.3329",
            "1410.4355",
            "1611.03941",
            "1601.06105",
        ],
    },
    {
        "id": "Q08",
        "language": "fr",
        "question": "Quelles sont les méthodes de recommandation basées sur le machine learning ?",
        "relevant_ids": [
            "1511.00792",
        ],
    },
    {
        "id": "Q09",
        "language": "en",
        "question": "How can neural networks be used for time series forecasting?",
        "relevant_ids": [
            "1703.07015",
            "1302.6210",
            "1703.04691",
        ],
    },
   
]


def calculate_metrics(results, relevant_ids, k):
    retrieved_ids = [
        result.get("metadata", {}).get("arxiv_id")
        for result in results[:k]
    ]

    retrieved_ids = [item for item in retrieved_ids if item]

    relevant = set(relevant_ids)
    if not relevant:
        return None, None, None, retrieved_ids

    hits = sum(1 for item in retrieved_ids if item in relevant)

    precision = hits / k
    recall = hits / len(relevant)

    reciprocal_rank = 0.0
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant:
            reciprocal_rank = 1 / rank
            break

    return precision, recall, reciprocal_rank, retrieved_ids


def deduplicate_by_article(results, k):
    """Keep only the highest-ranked chunk for each arXiv article."""
    unique_results = []
    seen_ids = set()

    for result in results:
        arxiv_id = result.get("metadata", {}).get("arxiv_id")

        if not arxiv_id or arxiv_id in seen_ids:
            continue

        seen_ids.add(arxiv_id)
        unique_results.append(result)

        if len(unique_results) == k:
            break

    return unique_results

def main():
    retriever = initialize_retriever(
        db_path=DB_PATH,
        collection_name=COLLECTION,
        model_name=MODEL,
        device="cpu",
    )

    rows = []

    try:
        print(f"Collection : {COLLECTION}")
        print(f"Nombre de chunks : {retriever.store.count}")
        print(f"Top K : {TOP_K}")

        for item in QUESTIONS:
            raw_results = retriever.retrieve(
                item["question"],
                top_k=TOP_K * 5,
            )

            results = deduplicate_by_article(raw_results, TOP_K)

            precision, recall, mrr, retrieved_ids = calculate_metrics(
                results,
                item["relevant_ids"],
                TOP_K,
            )

            rows.append({
                "question_id": item["id"],
                "language": item["language"],
                "question": item["question"],
                "relevant_ids": ";".join(item["relevant_ids"]),
                "retrieved_ids": ";".join(retrieved_ids),
                "precision_at_5": precision,
                "recall_at_5": recall,
                "reciprocal_rank": mrr,
            })

            print(f"\n--- {item['id']} ({item['language']}) ---")
            print("Question :", item["question"])

            for rank, result in enumerate(results, start=1):
                print(
                    f"{rank}. {result['title']} "
                    f"| score={result['score']:.4f} "
                    f"| arXiv={result['metadata'].get('arxiv_id')}"
                )

            if precision is None:
                print("Métriques : références pertinentes à annoter")
            else:
                print(
                    f"Precision@5={precision:.3f} | "
                    f"Recall@5={recall:.3f} | "
                    f"MRR={mrr:.3f}"
                )

        evaluated = [
            row for row in rows
            if row["precision_at_5"] is not None
        ]

        if evaluated:
            print("\n=== MOYENNES PROVISOIRES ===")
            for metric in (
                "precision_at_5",
                "recall_at_5",
                "reciprocal_rank",
            ):
                average = sum(row[metric] for row in evaluated) / len(evaluated)
                print(f"{metric}: {average:.4f}")

        output_dir = Path("data/arxiv/reports")
        output_dir.mkdir(parents=True, exist_ok=True)

        json_path = output_dir / "retrieval_benchmark.json"
        csv_path = output_dir / "retrieval_benchmark.csv"

        with json_path.open("w", encoding="utf-8") as file:
            json.dump(rows, file, ensure_ascii=False, indent=2)

        with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        print("\nRapports générés :")
        print(json_path)
        print(csv_path)

    finally:
        retriever.store.close()


if __name__ == "__main__":
    main()
