"""
Embedding models factory module.
Provides HuggingFaceEmbeddings (sentence-transformers/all-MiniLM-L6-v2) by default,
with configurable OpenAIEmbeddings and local TF-IDF fallback.
"""

from typing import List, Optional
import numpy as np
from langchain_core.embeddings import Embeddings

from src.config import config
from src.logger import logger

class FallbackTfidfEmbeddings(Embeddings):
    """Deterministic local TF-IDF embedding fallback for offline environments."""

    def __init__(self, n_features: int = 384) -> None:
        """Initializes the TF-IDF vectorizer fallback.

        Args:
            n_features: Dimension of output dense vectors.
        """
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.n_features = n_features
        self.vectorizer = TfidfVectorizer(
            max_features=n_features,
            stop_words="english",
            ngram_range=(1, 2)
        )
        self._is_fitted: bool = False

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embeds a list of document strings.

        Args:
            texts: List of text strings.

        Returns:
            List[List[float]]: List of dense L2-normalized float vectors.
        """
        if not texts:
            return []
        if not self._is_fitted:
            self.vectorizer.fit(texts)
            self._is_fitted = True
        mat = self.vectorizer.transform(texts).toarray().astype(np.float32)
        if mat.shape[1] < self.n_features:
            mat = np.pad(mat, ((0, 0), (0, self.n_features - mat.shape[1])), mode="constant")
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (mat / norms).tolist()

    def embed_query(self, text: str) -> List[float]:
        """Embeds a single query string.

        Args:
            text: Query string.

        Returns:
            List[float]: Dense L2-normalized float vector.
        """
        return self.embed_documents([text])[0]


def get_embedding_model(
    provider: Optional[str] = None,
    api_key: Optional[str] = None
) -> Embeddings:
    """Returns the configured Embeddings model instance.

    Args:
        provider: Provider name ('huggingface', 'openai', or 'local').
        api_key: Optional OpenAI API key override.

    Returns:
        Embeddings: LangChain Embeddings interface implementation.
    """
    prov = (provider or config.embedding_provider).lower()
    effective_openai_key = api_key or config.openai_api_key

    # 1. HuggingFace Embeddings (Default, Free, Local)
    if prov in {"huggingface", "hf", "sentence-transformers", "local"}:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            logger.info(f"Initializing HuggingFaceEmbeddings ({config.embedding_model})...")
            return HuggingFaceEmbeddings(
                model_name=config.embedding_model,
                encode_kwargs={"normalize_embeddings": True}
            )
        except Exception as e:
            logger.warning(f"Failed to load HuggingFaceEmbeddings ({e}). Falling back to TF-IDF.")

    # 2. OpenAI Embeddings
    if prov == "openai":
        if not effective_openai_key:
            logger.warning(
                "OpenAI embedding requested but OPENAI_API_KEY is not set. "
                "Falling back to HuggingFace."
            )
        else:
            try:
                from langchain_openai import OpenAIEmbeddings
                logger.info("Initializing OpenAIEmbeddings (text-embedding-3-small)...")
                return OpenAIEmbeddings(
                    model="text-embedding-3-small",
                    openai_api_key=effective_openai_key
                )
            except Exception as e:
                logger.warning(f"Failed to load OpenAIEmbeddings ({e}). Falling back to HuggingFace.")

    # 3. Fallback: Local TF-IDF Dense Embeddings
    logger.info("Using FallbackTfidfEmbeddings.")
    return FallbackTfidfEmbeddings()

# Backward-compatible alias
LocalDenseEmbeddings = get_embedding_model
