"""
FAISS Vector Store persistence and loading module.
Encapsulates index construction, serialization, and deserialization.
"""

import time
from pathlib import Path
from typing import List, Optional
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.config import config
from src.logger import logger

def build_vector_store(
    chunks: List[Document],
    embedding_model: Embeddings,
    save_path: Optional[Path | str] = None
) -> FAISS:
    """Builds a FAISS vector index from document chunks and persists to disk.

    Args:
        chunks: List of chunked Document objects.
        embedding_model: Embeddings implementation used to generate vectors.
        save_path: Filesystem path to persist the index. Defaults to config.vectorstore_dir.

    Returns:
        FAISS: Ingested FAISS vector store instance.

    Raises:
        ValueError: If chunks list is empty.
    """
    if not chunks:
        raise ValueError("Cannot build vector store from empty chunk list.")

    target_dir = Path(save_path) if save_path is not None else config.vectorstore_dir
    logger.info(f"Indexing {len(chunks)} chunks into FAISS vector store...")
    start_time = time.time()
    vector_store = FAISS.from_documents(chunks, embedding_model)
    elapsed = time.time() - start_time
    logger.info(f"FAISS indexing completed in {elapsed:.2f}s.")

    target_dir.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(target_dir))
    logger.info(f"FAISS index persisted to '{target_dir}'.")

    return vector_store

def load_vector_store(
    load_path: Optional[Path | str] = None,
    embedding_model: Optional[Embeddings] = None
) -> Optional[FAISS]:
    """Loads a persisted FAISS vector index from disk.

    allow_dangerous_deserialization=True is explicitly enabled because index files
    (index.faiss, index.pkl) are generated exclusively within our verified local
    ingestion pipeline and read locally without external untrusted input.

    Args:
        load_path: Directory where index files reside. Defaults to config.vectorstore_dir.
        embedding_model: Embeddings model used for queries.

    Returns:
        Optional[FAISS]: Loaded vector store instance, or None if files do not exist.
    """
    from src.embeddings import get_embedding_model

    target_dir = Path(load_path) if load_path is not None else config.vectorstore_dir
    index_file = target_dir / "index.faiss"
    pkl_file = target_dir / "index.pkl"

    if not (index_file.exists() and pkl_file.exists()):
        logger.warning(f"No FAISS index files found in '{target_dir}'.")
        return None

    embed_model = embedding_model or get_embedding_model()
    logger.info(f"Loading FAISS index from '{target_dir}'...")
    start_time = time.time()

    # allow_dangerous_deserialization=True: required by FAISS because document
    # metadata is stored via Python pickle. Safe as the index is created locally.
    vector_store = FAISS.load_local(
        folder_path=str(target_dir),
        embeddings=embed_model,
        allow_dangerous_deserialization=True
    )
    elapsed = time.time() - start_time
    logger.info(f"FAISS index loaded in {elapsed:.2f}s.")

    return vector_store

def get_or_build_vector_store(
    chunks: Optional[List[Document]] = None,
    embedding_model: Optional[Embeddings] = None,
    force_rebuild: bool = False
) -> FAISS:
    """Retrieves existing vector store from disk or builds from chunks if absent/forced."""
    from src.document_loader import load_and_chunk_documents
    from src.embeddings import get_embedding_model

    embed_model = embedding_model or get_embedding_model()

    if not force_rebuild:
        existing = load_vector_store(config.vectorstore_dir, embed_model)
        if existing is not None:
            return existing

    doc_chunks = chunks if chunks is not None else load_and_chunk_documents()
    return build_vector_store(doc_chunks, embed_model, save_path=config.vectorstore_dir)
