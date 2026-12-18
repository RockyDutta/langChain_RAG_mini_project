"""
Embeddings factory module for the RAG package.
Provides HuggingFaceEmbeddings (sentence-transformers/all-MiniLM-L6-v2) by default,
with configurable OpenAIEmbeddings and local TF-IDF fallback.

This module re-exports from src.embeddings for clean package-level access.
"""

from src.embeddings import get_embedding_model, FallbackTfidfEmbeddings, LocalDenseEmbeddings

__all__ = ["get_embedding_model", "FallbackTfidfEmbeddings", "LocalDenseEmbeddings"]
