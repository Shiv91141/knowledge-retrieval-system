"""
Top-k retrieval module using dense vector search.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple, Any

from .lexical_retriever import BM25Retriever
from .vector_store import VectorStore

_VECTOR_STORE: Optional[VectorStore] = None
_LEXICAL_RETRIEVER: Optional[BM25Retriever] = None


def _tokenize_query(text: str) -> list[str]:
    terms = re.findall(r"[a-zA-Z0-9]+", text.lower())
    stop = {
        "the", "is", "are", "a", "an", "in", "on", "for", "to", "of", "and",
        "how", "what", "when", "where", "why", "do", "i", "you", "it",
    }
    return [t for t in terms if t not in stop and len(t) > 2]


def _term_coverage_score(query_terms: list[str], text: str) -> float:
    if not query_terms:
        return 0.0
    lowered = text.lower()
    matched = 0
    for term in query_terms:
        if term in lowered:
            matched += 1
    return matched / len(query_terms)


def _apply_dense_term_boost(
    query: str,
    results: list[Tuple[Any, float]],
    term_boost: float,
) -> list[Tuple[Any, float]]:
    query_terms = _tokenize_query(query)
    if not query_terms:
        return results

    rescored: list[Tuple[Any, float]] = []
    for doc, dense_score in results:
        text = doc.get("text", "") if isinstance(doc, dict) else str(doc)
        coverage = _term_coverage_score(query_terms, text)
        final_score = float(dense_score) + (term_boost * coverage)
        rescored.append((doc, final_score))
    rescored.sort(key=lambda x: x[1], reverse=True)
    return rescored


def _apply_source_diversity(
    results: list[Tuple[Any, float]],
    k: int,
    source_max_chunks: int,
) -> list[Tuple[Any, float]]:
    if source_max_chunks <= 0:
        return results[:k]
    selected: list[Tuple[Any, float]] = []
    source_counts: dict[str, int] = {}
    overflow: list[Tuple[Any, float]] = []

    for doc, score in results:
        source = doc.get("source", "unknown") if isinstance(doc, dict) else "unknown"
        count = source_counts.get(source, 0)
        if count < source_max_chunks:
            selected.append((doc, score))
            source_counts[source] = count + 1
        else:
            overflow.append((doc, score))
        if len(selected) >= k:
            return selected

    for item in overflow:
        selected.append(item)
        if len(selected) >= k:
            break
    return selected[:k]


def set_vector_store(store: VectorStore) -> None:
    """Set the vector store used for retrieval."""
    global _VECTOR_STORE
    _VECTOR_STORE = store


def set_lexical_retriever(retriever: Optional[BM25Retriever]) -> None:
    """Set lexical retriever used for hybrid retrieval."""
    global _LEXICAL_RETRIEVER
    _LEXICAL_RETRIEVER = retriever


def _rrf_fuse(
    dense_results: list[Tuple[Any, float]],
    lexical_results: list[Tuple[Any, float]],
    k: int,
    rrf_k: int = 60,
) -> list[Tuple[Any, float]]:
    fused: dict[str, dict[str, Any]] = {}

    def _doc_key(doc: Any) -> str:
        if isinstance(doc, dict):
            return str(doc.get("chunk_uid") or doc.get("global_chunk_id") or id(doc))
        return str(id(doc))

    for rank, (doc, _) in enumerate(dense_results, start=1):
        key = _doc_key(doc)
        if key not in fused:
            fused[key] = {"doc": doc, "score": 0.0}
        fused[key]["score"] += 1.0 / (rrf_k + rank)

    for rank, (doc, _) in enumerate(lexical_results, start=1):
        key = _doc_key(doc)
        if key not in fused:
            fused[key] = {"doc": doc, "score": 0.0}
        fused[key]["score"] += 1.0 / (rrf_k + rank)

    ranked = [(item["doc"], float(item["score"])) for item in fused.values()]
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked[:k]


def retrieve_top_k(
    query_embedding: list[float],
    query_text: str = "",
    k: int = 10,
    strategy: str = "dense",
    candidate_multiplier: int = 5,
    term_boost: float = 0.25,
    source_max_chunks: int = 2,
    rrf_k: int = 60,
    vector_store: Optional[VectorStore] = None,
    lexical_retriever: Optional[BM25Retriever] = None,
) -> List[Tuple[Any, float]]:
    """Retrieve top-k documents based on query embedding."""
    store = vector_store or _VECTOR_STORE
    if store is None:
        raise ValueError("Vector store is not initialized.")
    lexical = lexical_retriever or _LEXICAL_RETRIEVER
    candidate_k = max(k, k * max(candidate_multiplier, 1))
    dense_results = store.search(query_embedding, k=candidate_k)
    if query_text.strip():
        dense_results = _apply_dense_term_boost(query_text, dense_results, term_boost=term_boost)

    if strategy.lower().strip() == "hybrid" and lexical is not None and query_text.strip():
        lexical_results = lexical.search(query_text, k=candidate_k)
        fused = _rrf_fuse(dense_results, lexical_results, k=candidate_k, rrf_k=rrf_k)
        return _apply_source_diversity(fused, k=k, source_max_chunks=source_max_chunks)

    return _apply_source_diversity(dense_results, k=k, source_max_chunks=source_max_chunks)
