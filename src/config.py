"""
Application configuration module.
Reads settings from environment variables and .env with sensible defaults.
Uses pathlib.Path for all filesystem paths to prevent hardcoded string paths.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# Base directory for the project
BASE_DIR: Path = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

@dataclass
class AppConfig:
    """Central application configuration dataclass."""

    # Base paths
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / Path(os.getenv("DATA_DIR", "data/raw"))
    data_raw_dir: Path = BASE_DIR / Path(os.getenv("DATA_DIR", "data/raw"))
    vectorstore_dir: Path = BASE_DIR / Path(os.getenv("VECTORSTORE_DIR", "vectorstore"))
    logs_dir: Path = BASE_DIR / "logs"

    # Ingestion & Chunking parameters
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))

    # Embeddings configuration
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    hf_embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "huggingface").lower()

    # LLM configuration
    llm_provider: str = os.getenv("LLM_PROVIDER", "mock").lower()
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3")
    temperature: float = float(os.getenv("TEMPERATURE", "0.0"))

    # Retrieval and history parameters
    top_k: int = int(os.getenv("TOP_K", "4"))
    max_history_turns: int = int(os.getenv("MAX_HISTORY_TURNS", "5"))

    # API Keys
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")

    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()

    def __post_init__(self) -> None:
        """Ensures all configured directories exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

# Instantiate singleton configuration instance
config: AppConfig = AppConfig()

# Export module-level aliases for backward compatibility
DATA_DIR: Path = config.data_dir
DATA_RAW_DIR: Path = config.data_dir
VECTORSTORE_DIR: Path = config.vectorstore_dir
DOCUMENTS_DIR: Path = config.data_dir
INDEX_DIR: Path = config.vectorstore_dir
CHUNK_SIZE: int = config.chunk_size
CHUNK_OVERLAP: int = config.chunk_overlap
TOP_K: int = config.top_k
MAX_HISTORY_TURNS: int = config.max_history_turns
LLM_PROVIDER: str = config.llm_provider
EMBEDDING_MODEL: str = config.embedding_model
HF_EMBEDDING_MODEL: str = config.embedding_model
EMBEDDING_PROVIDER: str = config.embedding_provider
OPENAI_MODEL: str = config.openai_model
OPENAI_MODEL_NAME: str = config.openai_model
OLLAMA_MODEL: str = config.ollama_model
TEMPERATURE: float = config.temperature
OPENAI_API_KEY: str = config.openai_api_key
LOG_LEVEL: str = config.log_level
