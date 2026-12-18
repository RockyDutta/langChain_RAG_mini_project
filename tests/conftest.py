"""
Pytest configuration and shared fixtures for the RAG test suite.
Provides module-scoped fixtures for the RAG service and temporary directories.
"""

import pytest
from pathlib import Path
from src.config import config
from src.rag.chain import build_rag_chain, RagService


@pytest.fixture(scope="session")
def rag_service() -> RagService:
    """Builds a module-scoped RagService for integration tests.

    Returns:
        RagService: Configured RAG service instance with mock LLM.
    """
    return build_rag_chain(settings=config)


@pytest.fixture(scope="session")
def raw_data_dir() -> Path:
    """Returns the path to the raw Wikipedia article directory.

    Returns:
        Path: Configured data_raw_dir.
    """
    return config.data_raw_dir


@pytest.fixture(scope="session")
def vectorstore_dir() -> Path:
    """Returns the configured vectorstore persistence directory.

    Returns:
        Path: Configured vectorstore_dir.
    """
    return config.vectorstore_dir
