"""
Unit tests for the document splitting module.
Covers RecursiveCharacterTextSplitter behavior, chunk_id assignment,
overlap bounds, and metadata inheritance across splits.
"""

import pytest
from pathlib import Path
from src.document_loader import load_documents, split_documents
from src.rag.splitter import split_documents as rag_split_documents
from src.config import config


@pytest.fixture(scope="module")
def sample_docs():
    """Loads a small subset of raw documents for splitter testing."""
    return load_documents(config.data_raw_dir)[:3]


def test_split_produces_more_chunks_than_docs(sample_docs):
    """Splitting 3 documents should produce strictly more chunks."""
    chunks = split_documents(sample_docs, chunk_size=800, chunk_overlap=150)
    assert len(chunks) > len(sample_docs), (
        f"Expected more chunks than docs. Got {len(chunks)} chunks from {len(sample_docs)} docs."
    )


def test_chunk_id_format(sample_docs):
    """Every chunk must have a chunk_id in the format '<stem>#chunk_<n>'."""
    chunks = split_documents(sample_docs, chunk_size=800, chunk_overlap=150)
    for chunk in chunks:
        assert "chunk_id" in chunk.metadata, "chunk_id missing from chunk metadata"
        assert "#chunk_" in chunk.metadata["chunk_id"], (
            f"chunk_id format incorrect: {chunk.metadata['chunk_id']}"
        )


def test_chunk_size_bound(sample_docs):
    """No chunk should significantly exceed the configured chunk_size."""
    chunk_size = 800
    chunks = split_documents(sample_docs, chunk_size=chunk_size, chunk_overlap=150)
    # Allow 20% slack because RecursiveCharacterTextSplitter may overshoot on atomic tokens
    for chunk in chunks:
        assert len(chunk.page_content) <= chunk_size * 1.2, (
            f"Chunk exceeds bound: {len(chunk.page_content)} chars"
        )


def test_metadata_inheritance(sample_docs):
    """Each chunk should inherit title, url, and source from its parent document."""
    chunks = split_documents(sample_docs, chunk_size=800, chunk_overlap=150)
    for chunk in chunks:
        assert "title" in chunk.metadata, "title metadata missing"
        assert "url" in chunk.metadata, "url metadata missing"
        assert "source" in chunk.metadata, "source metadata missing"


def test_chunk_index_sequential(sample_docs):
    """chunk_index values per document should be sequential starting from 0."""
    chunks = split_documents(sample_docs[:1], chunk_size=800, chunk_overlap=150)
    for expected_idx, chunk in enumerate(chunks):
        assert chunk.metadata["chunk_index"] == expected_idx, (
            f"Expected chunk_index={expected_idx}, got {chunk.metadata['chunk_index']}"
        )


def test_rag_splitter_re_export(sample_docs):
    """src.rag.splitter.split_documents should re-export the same function."""
    chunks_direct = split_documents(sample_docs, chunk_size=800, chunk_overlap=150)
    chunks_via_rag = rag_split_documents(sample_docs, chunk_size=800, chunk_overlap=150)
    assert len(chunks_direct) == len(chunks_via_rag), (
        "Re-exported splitter should produce identical chunk counts"
    )


def test_empty_document_list():
    """Splitting an empty list should return an empty list without errors."""
    result = split_documents([])
    assert result == [], "Expected empty list from empty input"


def test_configurable_chunk_size(sample_docs):
    """Smaller chunk_size should produce more chunks than larger chunk_size."""
    chunks_small = split_documents(sample_docs, chunk_size=400, chunk_overlap=50)
    chunks_large = split_documents(sample_docs, chunk_size=1200, chunk_overlap=200)
    assert len(chunks_small) > len(chunks_large), (
        "Smaller chunk_size should yield more chunks"
    )
