"""
Data models for the RAG pipeline.
Defines RagResult and RagSource.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from src.llm_factory import MockChatModel

@dataclass
class RagSource:
    """Represents a citation source with metadata and preview snippet.

    Attributes:
        id: Ordinal citation index (1, 2, ...).
        title: Document title.
        url: Source Wikipedia URL.
        file: Source markdown filename.
        chunk_id: Unique chunk identifier.
        snippet: Relevant text snippet preview.
    """
    id: int
    title: str
    url: str
    file: str
    chunk_id: str
    snippet: str

    def to_dict(self) -> Dict[str, Any]:
        """Converts RagSource to dictionary representation."""
        return {
            "id": self.id,
            "title": self.title,
            "url": self.url,
            "file": self.file,
            "chunk_id": self.chunk_id,
            "snippet": self.snippet
        }

@dataclass
class RagResult:
    """Structured response returned by RagService.ask().

    Attributes:
        answer: Generated answer text.
        sources: Deduplicated per-document citation sources.
        standalone_question: Query after history-aware condensation.
        latency_ms: Total execution latency in milliseconds.
    """
    answer: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    standalone_question: str = ""
    latency_ms: float = 0.0

__all__ = ["RagSource", "RagResult", "MockChatModel"]
