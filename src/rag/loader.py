"""
Document loading module for the RAG package.
Uses DirectoryLoader and TextLoader to ingest raw markdown files
and attaches source, title, and url metadata to each document.

This module re-exports from src.document_loader for clean package-level access.
"""

from src.document_loader import (
    parse_header_metadata,
    load_documents,
    split_documents,
    load_and_chunk_documents,
    load_raw_documents,
)

__all__ = [
    "parse_header_metadata",
    "load_documents",
    "split_documents",
    "load_and_chunk_documents",
    "load_raw_documents",
]
