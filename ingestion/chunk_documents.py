"""
Document chunking logic with configurable chunk size and overlap.
"""
from __future__ import annotations

from typing import Any, Dict, List

from .clean_text import clean_text

def chunk_text(text: str, chunk_size: int = 512, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks."""
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    tokens = text.split()
    if not tokens:
        return []

    chunks: List[str] = []
    start = 0
    step = chunk_size - overlap
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk = " ".join(tokens[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def chunk_documents(documents: list[Any], **kwargs) -> list[Dict[str, Any]]:
    """Process multiple documents into chunks."""
    chunk_size = kwargs.get("chunk_size", 512)
    overlap = kwargs.get("overlap", 50)
    apply_cleaning = kwargs.get("clean", True)

    chunks: List[Dict[str, Any]] = []
    for doc in documents:
        if isinstance(doc, dict):
            text = doc.get("text", "")
            source = doc.get("path") or doc.get("file_name") or "unknown"
            metadata = {k: v for k, v in doc.items() if k != "text"}
        else:
            text = str(doc)
            source = "unknown"
            metadata = {}

        if apply_cleaning:
            text = clean_text(text)
        if not text:
            continue

        for idx, chunk in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=overlap)):
            chunks.append(
                {
                    "text": chunk,
                    "chunk_id": idx,
                    "source": source,
                    "metadata": metadata,
                }
            )
    return chunks
