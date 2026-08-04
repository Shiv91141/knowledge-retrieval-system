"""
Shared, low-level ranking-metric primitives.

This is the single source of truth for DCG/NDCG, precision@k, recall@k,
mean, and related math. `evaluation/evaluate.py` (TREC run-file comparison)
and `training/evaluate.py` (in-memory reranker CV scoring) both import from
here instead of each maintaining their own copy.
"""

from __future__ import annotations

import math
from typing import Iterable


def mean(values: Iterable[float]) -> float:
    materialized = list(values)
    if not materialized:
        return 0.0
    return float(sum(materialized) / len(materialized))


def dcg(relevances: list[float], k: int) -> float:
    """Discounted Cumulative Gain over the first k relevances (rank-1-indexed gain)."""
    score = 0.0
    for rank, rel in enumerate(relevances[:k], start=1):
        if rel <= 0:
            continue
        score += (2.0**rel - 1.0) / math.log2(rank + 1)
    return score


def ndcg(relevances: list[float], k: int) -> float:
    """Normalized DCG: dcg(actual order) / dcg(ideal order)."""
    actual = dcg(relevances, k)
    ideal = dcg(sorted(relevances, reverse=True), k)
    return actual / ideal if ideal > 0 else 0.0


def precision_at_k(hits: int, k: int) -> float:
    if k <= 0:
        return 0.0
    return hits / float(k)


def recall_at_k(hits: int, num_relevant: int) -> float:
    if num_relevant <= 0:
        return 0.0
    return hits / float(num_relevant)


def reciprocal_rank(relevances: list[float]) -> float:
    for rank, rel in enumerate(relevances, start=1):
        if rel > 0:
            return 1.0 / rank
    return 0.0
