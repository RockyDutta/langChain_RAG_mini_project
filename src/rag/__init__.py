"""
src.rag package exports.
"""
from src.rag.models import RagResult, RagSource, MockChatModel
from src.rag.chain import RagService, build_rag_chain
from src.rag.prompts import get_qa_prompt, get_rephrase_prompt
from src.rag.utils import format_context_for_prompt, format_and_deduplicate_sources

def run_ingest(*args, **kwargs):
    """Lazy loader for ingestion pipeline to avoid runpy circular execution warnings."""
    from src.rag.ingest import run_ingest as _run_ingest
    return _run_ingest(*args, **kwargs)

__all__ = [
    "RagResult",
    "RagSource",
    "MockChatModel",
    "RagService",
    "build_rag_chain",
    "run_ingest",
    "get_qa_prompt",
    "get_rephrase_prompt",
    "format_context_for_prompt",
    "format_and_deduplicate_sources"
]
