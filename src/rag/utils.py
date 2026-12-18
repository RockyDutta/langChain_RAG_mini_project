"""
Citation and context formatting utilities.
Deduplicates sources per document while tracking multiple chunk IDs and snippets.
"""

from typing import Any, Dict, List
from langchain_core.documents import Document
from src.rag.models import RagSource

def format_context_for_prompt(documents: List[Document]) -> str:
    """Formats retrieved document chunks into numbered citation blocks for prompt context.

    Args:
        documents: List of retrieved LangChain Document chunks.

    Returns:
        str: Formatted context block with [1], [2], ... prefixes.
    """
    if not documents:
        return "No relevant context found."

    context_blocks: List[str] = []
    for idx, doc in enumerate(documents, 1):
        meta = doc.metadata or {}
        chunk_id = meta.get("chunk_id", f"chunk_{idx}")
        title = meta.get("title", "Document")
        url = meta.get("url", "")
        url_info = f" ({url})" if url else ""
        content = doc.page_content.strip()

        block = f"[{idx}] Source: {title}{url_info} [ID: {chunk_id}]\n{content}"
        context_blocks.append(block)

    return "\n\n".join(context_blocks)

def format_and_deduplicate_sources(documents: List[Document]) -> List[Dict[str, Any]]:
    """Deduplicates sources per document while preserving chunk IDs and snippets.

    Args:
        documents: List of retrieved LangChain Document chunks.

    Returns:
        List[Dict[str, Any]]: Deduplicated list of source dictionaries.
    """
    if not documents:
        return []

    # Map: canonical document key -> dict containing aggregated chunks & snippets
    doc_map: Dict[str, Dict[str, Any]] = {}
    citation_order: List[str] = []

    for doc in documents:
        meta = doc.metadata or {}
        title = meta.get("title", "Document")
        url = meta.get("url", "")
        file_name = meta.get("file_name", "document.md")
        chunk_id = meta.get("chunk_id", "chunk")

        # Create snippet: clean whitespace and truncate to first 200 chars
        clean_text = " ".join(doc.page_content.strip().split())
        snippet = clean_text[:200] + "..." if len(clean_text) > 200 else clean_text

        doc_key = title.lower()

        if doc_key not in doc_map:
            doc_map[doc_key] = {
                "title": title,
                "url": url,
                "file": file_name,
                "chunk_ids": [chunk_id],
                "snippets": [snippet]
            }
            citation_order.append(doc_key)
        else:
            if chunk_id not in doc_map[doc_key]["chunk_ids"]:
                doc_map[doc_key]["chunk_ids"].append(chunk_id)
            if snippet not in doc_map[doc_key]["snippets"] and len(doc_map[doc_key]["snippets"]) < 2:
                doc_map[doc_key]["snippets"].append(snippet)

    # Format into structured list with sequential IDs [1], [2], ...
    sources: List[Dict[str, Any]] = []
    for idx, key in enumerate(citation_order, 1):
        item = doc_map[key]
        rag_source = RagSource(
            id=idx,
            title=item["title"],
            url=item["url"],
            file=item["file"],
            chunk_id=", ".join(item["chunk_ids"]),
            snippet=item["snippets"][0] if item["snippets"] else ""
        )
        sources.append(rag_source.to_dict())

    return sources
