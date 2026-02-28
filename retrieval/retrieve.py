"""
Top-k retrieval module using dense vector search.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Any

from .vector_store import VectorStore

_VECTOR_STORE: Optional[VectorStore] = None


def set_vector_store(store: VectorStore) -> None:
    """Set the vector store used for retrieval."""
    global _VECTOR_STORE
    _VECTOR_STORE = store

def retrieve_top_k(
    query_embedding: list[float],
    k: int = 10,
    vector_store: Optional[VectorStore] = None,
) -> List[Tuple[Any, float]]:
    """Retrieve top-k documents based on query embedding."""
    store = vector_store or _VECTOR_STORE
    if store is None:
        raise ValueError("Vector store is not initialized.")
    return store.search(query_embedding, k=k)
