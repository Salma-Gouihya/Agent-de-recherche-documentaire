"""Persistent vector storage and semantic retrieval for the document corpus."""

from retrieval.config import DEFAULT_EMBEDDING_MODEL
from retrieval.retriever import initialize_retriever, retrieve_documents

__all__ = ["DEFAULT_EMBEDDING_MODEL", "initialize_retriever", "retrieve_documents"]
