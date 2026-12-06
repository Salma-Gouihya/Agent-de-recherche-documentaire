"""Shared configuration for indexing and retrieval."""

from pathlib import Path

DEFAULT_DB_PATH = Path("vector_db")
DEFAULT_COLLECTION_NAME = "document_chunks"
DEFAULT_CHUNKS_PATH = Path("data") / "processed" / "chunks.json"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_DEVICE = "cpu"
DEFAULT_BATCH_SIZE = 64
