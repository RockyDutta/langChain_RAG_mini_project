"""
Application configuration module for the RAG package.
Reads settings from environment variables and .env with sensible defaults.
Uses pathlib.Path for all filesystem paths.

This module re-exports from src.config for clean package-level access.
"""

from src.config import AppConfig, config, BASE_DIR

__all__ = ["AppConfig", "config", "BASE_DIR"]
