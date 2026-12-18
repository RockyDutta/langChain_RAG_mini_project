"""
Text splitting module for the RAG package.
Provides RecursiveCharacterTextSplitter-based document chunking
with configurable chunk_size, chunk_overlap, and chunk_id metadata.

This module re-exports from src.document_loader for clean package-level access.
"""

from src.document_loader import split_documents, load_and_chunk_documents

__all__ = ["split_documents", "load_and_chunk_documents"]
