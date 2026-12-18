import pytest
from pathlib import Path
from src.document_loader import (
    load_documents,
    split_documents,
    load_and_chunk_documents,
    parse_header_metadata
)
from src.config import config

def test_parse_header_metadata():
    sample_text = (
        "# Artificial Neural Network\n\n"
        "**Source URL**: [https://en.wikipedia.org/wiki/Artificial_neural_network](https://en.wikipedia.org/wiki/Artificial_neural_network)\n"
        "**Attribution & License**: CC BY-SA 4.0\n\n"
        "An artificial neural network is a computational model..."
    )
    meta = parse_header_metadata(sample_text)
    assert meta["title"] == "Artificial Neural Network"
    assert "https://en.wikipedia.org/wiki/Artificial_neural_network" in meta["url"]

def test_load_documents_from_raw():
    docs = load_documents(config.data_raw_dir)
    assert len(docs) == 15, f"Expected exactly 15 Wikipedia articles in data/raw/, found {len(docs)}"
    for doc in docs:
        assert doc.page_content.strip() != ""
        assert "source" in doc.metadata
        assert "title" in doc.metadata
        assert "url" in doc.metadata
        assert "wikipedia.org" in doc.metadata["url"]

def test_split_documents_chunks():
    raw_docs = load_documents(config.data_raw_dir)[:3]
    chunks = split_documents(raw_docs, chunk_size=800, chunk_overlap=150)
    assert len(chunks) > len(raw_docs)
    for chunk in chunks:
        assert "chunk_id" in chunk.metadata
        assert "#chunk_" in chunk.metadata["chunk_id"]
        assert "url" in chunk.metadata
        assert "title" in chunk.metadata
