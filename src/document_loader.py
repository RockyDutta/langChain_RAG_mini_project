"""
Document loading and text splitting module.
Loads Markdown documents using DirectoryLoader and TextLoader, extracts header metadata,
and splits text using RecursiveCharacterTextSplitter with chunk_id tracking.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import config
from src.logger import logger

def parse_header_metadata(content: str) -> Dict[str, str]:
    """Parses markdown header metadata for title, url, and attribution.

    Args:
        content: Raw markdown text string.

    Returns:
        Dict[str, str]: Extracted metadata containing title, url, and attribution.
    """
    metadata: Dict[str, str] = {
        "title": "Untitled Document",
        "url": "",
        "attribution": "Wikipedia contributors (CC BY-SA 4.0)"
    }

    # Extract H1 title: # Title
    title_match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
    if title_match:
        metadata["title"] = title_match.group(1).strip()

    # Extract Source URL: **Source URL**: [url](url)
    url_match = re.search(r"\*\*Source URL\*\*:\s*\[([^\]]+)\]\(([^)]+)\)", content)
    if url_match:
        metadata["url"] = url_match.group(2).strip()

    # Extract Attribution
    attr_match = re.search(r"\*\*Attribution & License\*\*:\s*(.+)$", content, re.MULTILINE)
    if attr_match:
        metadata["attribution"] = attr_match.group(1).strip()

    return metadata

def load_documents(directory_path: Optional[Path | str] = None) -> List[Document]:
    """Loads all Markdown documents from target directory using DirectoryLoader + TextLoader.

    Attaches source (file path), title, url, and file_name to each Document's metadata.

    Args:
        directory_path: Target directory path. Defaults to config.data_dir.

    Returns:
        List[Document]: List of loaded LangChain Document objects.
    """
    dir_path = Path(directory_path) if directory_path is not None else config.data_dir

    if not dir_path.exists():
        logger.warning(f"Document directory '{dir_path}' does not exist.")
        return []

    logger.info(f"Loading documents from {dir_path} using DirectoryLoader + TextLoader...")
    loader = DirectoryLoader(
        str(dir_path),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    raw_docs: List[Document] = loader.load()
    processed_docs: List[Document] = []

    for doc in raw_docs:
        meta = parse_header_metadata(doc.page_content)
        file_path = Path(doc.metadata.get("source", ""))
        doc.metadata.update({
            "source": str(file_path),
            "file_name": file_path.name,
            "title": meta["title"],
            "url": meta["url"],
            "attribution": meta["attribution"]
        })
        processed_docs.append(doc)

    logger.info(f"Loaded {len(processed_docs)} documents with metadata (source, title, url).")
    return processed_docs

def split_documents(
    documents: List[Document],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None
) -> List[Document]:
    """Splits documents into overlapping chunks and attaches unique chunk_id metadata.

    Args:
        documents: List of raw LangChain Document objects.
        chunk_size: Maximum characters per chunk. Defaults to config.chunk_size.
        chunk_overlap: Overlapping character count. Defaults to config.chunk_overlap.

    Returns:
        List[Document]: List of chunked Document objects with unique chunk_id metadata.
    """
    c_size = chunk_size if chunk_size is not None else config.chunk_size
    c_overlap = chunk_overlap if chunk_overlap is not None else config.chunk_overlap

    logger.info(f"Splitting {len(documents)} documents with chunk_size={c_size}, chunk_overlap={c_overlap}...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=c_size,
        chunk_overlap=c_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len
    )

    chunks: List[Document] = splitter.split_documents(documents)

    # Attach sequential per-document chunk_id: e.g. "01_machine_learning#chunk_1"
    doc_chunk_counters: Dict[str, int] = {}
    for chunk in chunks:
        file_name = chunk.metadata.get("file_name", "doc")
        base_name = Path(file_name).stem
        doc_chunk_counters[base_name] = doc_chunk_counters.get(base_name, 0) + 1
        chunk_index = doc_chunk_counters[base_name]
        chunk.metadata["chunk_id"] = f"{base_name}#chunk_{chunk_index}"

    logger.info(f"Produced {len(chunks)} chunks with chunk_id metadata.")
    return chunks

def load_and_chunk_documents(
    directory_path: Optional[Path | str] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None
) -> List[Document]:
    """Convenience helper: loads and splits documents in a single call."""
    docs = load_documents(directory_path)
    return split_documents(docs, chunk_size, chunk_overlap)
