"""Run one real retrieval query without invoking an LLM."""

import argparse
import json
import logging
import sys
from pathlib import Path

from processing.embeddings import EmbeddingError
from retrieval.config import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DB_PATH,
    DEFAULT_DEVICE,
    DEFAULT_EMBEDDING_MODEL,
)
from retrieval.retriever import (
    EmptyQueryError,
    RetrievalError,
    close_retriever,
    initialize_retriever,
    retrieve_documents,
)
from retrieval.vector_store import VectorStoreError

logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test real retrieval without an LLM.")
    parser.add_argument("--query", default="What is retrieval-augmented generation?")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--cache-folder", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    try:
        initialize_retriever(
            db_path=args.db_path,
            collection_name=args.collection,
            model_name=args.model,
            device=args.device,
            cache_folder=str(args.cache_folder) if args.cache_folder else None,
            local_files_only=args.local_files_only,
        )
        results = retrieve_documents(args.query, top_k=args.top_k)
        if not results:
            print("Retrieval returned no results; verify the indexed collection.", file=sys.stderr)
            return 1
        print(json.dumps(results, ensure_ascii=True, indent=2))
        return 0
    except (ValueError, EmptyQueryError, EmbeddingError, RetrievalError, VectorStoreError) as exc:
        logger.error("Retrieval smoke test failed: %s", exc)
        return 1
    finally:
        close_retriever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
