"""
FAISS vector store module for the RAG package.
Encapsulates index construction, serialization, and deserialization.
Persists and loads FAISS indexes from the configured vectorstore/ directory.

This module re-exports from src.vector_store for clean package-level access.
"""

from src.vector_store import (
    build_vector_store,
    load_vector_store,
    get_or_build_vector_store,
)

__all__ = ["build_vector_store", "load_vector_store", "get_or_build_vector_store"]
