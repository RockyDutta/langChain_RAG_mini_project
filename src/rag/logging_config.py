"""
Centralized logging configuration for the RAG pipeline.
Configures structured console and file handlers respecting LOG_LEVEL.

This module re-exports from src.logger for clean package-level access.
"""

from src.logger import setup_logger, logger

__all__ = ["setup_logger", "logger"]
