"""
Document Ingestion CLI module.
Callable via `python -m src.rag.ingest [--rebuild]`.
Loads documents, splits into chunks, embeds, and persists FAISS index.
"""

import argparse
import sys
import time
from pathlib import Path

# Add project root to path
ROOT: Path = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.config import config
from src.document_loader import load_documents, split_documents
from src.embeddings import get_embedding_model
from src.logger import logger
from src.vector_store import build_vector_store

def run_ingest(rebuild: bool = False) -> bool:
    """Executes the ingestion pipeline.

    Loads documents, splits into chunks, computes telemetry,
    embeds chunks, and persists to vectorstore/.

    Args:
        rebuild: If True, forces index re-construction even if index exists.

    Returns:
        bool: True if ingestion completed, False if skipped or failed.
    """
    index_file: Path = config.vectorstore_dir / "index.faiss"
    pkl_file: Path = config.vectorstore_dir / "index.pkl"

    if index_file.exists() and pkl_file.exists() and not rebuild:
        logger.info(
            f"FAISS index already exists at '{config.vectorstore_dir}'. "
            "Skipping ingestion. Pass --rebuild to force rebuild."
        )
        return False

    start_time = time.time()
    logger.info(f"Starting ingestion pipeline from '{config.data_dir}'...")

    # Step 1: Load documents
    docs = load_documents(config.data_dir)
    if not docs:
        logger.error(f"No documents found to ingest in '{config.data_dir}'.")
        return False

    # Step 2: Split documents
    chunks = split_documents(docs, chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap)
    if not chunks:
        logger.error("Splitting resulted in 0 chunks.")
        return False

    # Compute statistics
    num_docs = len(docs)
    num_chunks = len(chunks)
    avg_chunk_len = sum(len(c.page_content) for c in chunks) / num_chunks

    # Step 3: Embed and build FAISS vector index
    embedding_model = get_embedding_model(config.embedding_provider)
    build_vector_store(chunks, embedding_model, save_path=config.vectorstore_dir)

    total_time = time.time() - start_time
    logger.info(
        f"Ingestion complete: {num_docs} docs, {num_chunks} chunks, "
        f"avg chunk length: {avg_chunk_len:.1f} chars, time taken: {total_time:.2f}s."
    )
    return True

def main() -> None:
    """CLI entry point for document ingestion."""
    parser = argparse.ArgumentParser(
        description="Ingest and index documents into FAISS vectorstore (python -m src.rag.ingest [--rebuild])"
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild index even if it already exists."
    )
    args = parser.parse_args()
    run_ingest(rebuild=args.rebuild)

if __name__ == "__main__":
    main()
