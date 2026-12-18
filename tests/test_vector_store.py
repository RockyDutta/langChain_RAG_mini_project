import pytest
import numpy as np
from src.config import config
from src.embeddings import get_embedding_model
from src.vector_store import build_vector_store, load_vector_store
from src.document_loader import load_and_chunk_documents

def test_huggingface_embeddings():
    embed_model = get_embedding_model("huggingface")
    test_texts = [
        "Machine learning is a field of artificial intelligence.",
        "Deep learning uses artificial neural networks with multiple layers."
    ]
    vecs = embed_model.embed_documents(test_texts)
    assert len(vecs) == 2
    assert len(vecs[0]) == 384
    norm = np.linalg.norm(vecs[0])
    assert np.isclose(norm, 1.0, atol=1e-2)

def test_faiss_vector_store_persistence(tmp_path):
    embed_model = get_embedding_model("huggingface")
    chunks = load_and_chunk_documents()[:5]

    # Build and persist to temporary directory
    store = build_vector_store(chunks, embed_model, save_path=tmp_path / "test_store")
    assert store is not None

    # Load from temporary directory using allow_dangerous_deserialization
    loaded = load_vector_store(tmp_path / "test_store", embed_model)
    assert loaded is not None

    results = loaded.similarity_search("neural network", k=2)
    assert len(results) == 2
    assert "chunk_id" in results[0].metadata

def test_fallback_tfidf_embeddings():
    from src.embeddings import FallbackTfidfEmbeddings
    embed = FallbackTfidfEmbeddings(n_features=384)
    texts = ["machine learning algorithms", "artificial neural networks"]
    vecs = embed.embed_documents(texts)
    assert len(vecs) == 2
    assert len(vecs[0]) == 384
    q_vec = embed.embed_query("deep learning")
    assert len(q_vec) == 384
