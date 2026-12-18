"""
Centralized logging configuration module.
Provides structured and leveled logging across all RAG modules.
Respects LOG_LEVEL environment variable (DEBUG, INFO, WARNING, ERROR).
"""

import logging
import sys
from pathlib import Path
from src.config import config

def setup_logger(name: str = "rag_pipeline") -> logging.Logger:
    """Configures and returns a centralized logger with console and file handlers.

    Args:
        name: Name of the logger instance.

    Returns:
        logging.Logger: Configured logger.
    """
    logger = logging.getLogger(name)

    # Avoid duplicate handlers if already initialized
    if logger.hasHandlers():
        return logger

    # Resolve log level from config
    level = getattr(logging, config.log_level.upper(), logging.INFO)
    logger.setLevel(level)

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # 1. Console stream handler (stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 2. File handler in logs directory
    try:
        log_file: Path = config.logs_dir / "rag.log"
        file_handler = logging.FileHandler(str(log_file), encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception:
        pass  # Gracefully fall back to console only if filesystem permissions restrict writing

    return logger

# Global singleton logger instance
logger: logging.Logger = setup_logger()
