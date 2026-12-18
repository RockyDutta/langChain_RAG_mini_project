"""
LLM factory module for the RAG package.
Instantiates MockChatModel (default), ChatOpenAI, or ChatOllama
based on the LLM_PROVIDER configuration setting.

Providers:
    mock    - Deterministic extractive model, zero API keys required (default).
    openai  - ChatOpenAI (gpt-4o-mini by default), requires OPENAI_API_KEY.
    ollama  - ChatOllama for local Ollama-served models.

This module re-exports from src.llm_factory for clean package-level access.
"""

from src.llm_factory import get_llm, MockChatModel, GroundedExtractiveLLM

__all__ = ["get_llm", "MockChatModel", "GroundedExtractiveLLM"]
