"""
Evaluation module for ranking metrics (NDCG, MRR, etc.).
"""

from __future__ import annotations

import math
import re
from typing import Iterable, Optional, Sequence


def _dcg(relevances: list[float], k: int) -> float:
    score = 0.0
    for i, rel in enumerate(relevances[:k]):
        if rel <= 0:
            continue
        score += (2.0 ** rel - 1.0) / math.log2(i + 2)
    return score


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _dedupe_preserve_order(values: Sequence[int]) -> list[int]:
    seen: set[int] = set()
    deduped: list[int] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def _prepare_rankings(
    predictions: list[list[int]],
    ground_truth: list[list[int]],
) -> tuple[list[list[int]], list[set[int]]]:
    clean_predictions: list[list[int]] = []
    clean_ground_truth: list[set[int]] = []
    for pred_ids, gt_ids in zip(predictions, ground_truth):
        clean_pred = _dedupe_preserve_order([int(x) for x in pred_ids])
        gt_set = set(int(x) for x in gt_ids)
        clean_predictions.append(clean_pred)
        clean_ground_truth.append(gt_set)
    return clean_predictions, clean_ground_truth


def _prepare_sources(
    raw_predictions: list[list[int]],
    raw_sources: list[list[str]],
) -> list[list[str]]:
    aligned_sources: list[list[str]] = []
    for pred_ids, sources in zip(raw_predictions, raw_sources):
        seen: set[int] = set()
        current_sources: list[str] = []
        for idx, doc_id in enumerate(pred_ids):
            doc_key = int(doc_id)
            if doc_key in seen:
                continue
            seen.add(doc_key)
            current_sources.append(str(sources[idx]) if idx < len(sources) else "")
        aligned_sources.append(current_sources)
    return aligned_sources


def _normalize_answer(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def compute_exact_match(predictions: list[str], references: list[str]) -> float:
    """Compute exact match over normalized answers."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    if not predictions:
        return 0.0
    correct = 0
    for pred, ref in zip(predictions, references):
        if _normalize_answer(pred) == _normalize_answer(ref):
            correct += 1
    return correct / len(predictions)


def compute_token_f1(predictions: list[str], references: list[str]) -> float:
    """Compute average token-level F1 over normalized answers."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    if not predictions:
        return 0.0

    f1_scores: list[float] = []
    for pred, ref in zip(predictions, references):
        pred_tokens = _normalize_answer(pred).split()
        ref_tokens = _normalize_answer(ref).split()

        if not pred_tokens and not ref_tokens:
            f1_scores.append(1.0)
            continue
        if not pred_tokens or not ref_tokens:
            f1_scores.append(0.0)
            continue

        pred_counts: dict[str, int] = {}
        ref_counts: dict[str, int] = {}
        for token in pred_tokens:
            pred_counts[token] = pred_counts.get(token, 0) + 1
        for token in ref_tokens:
            ref_counts[token] = ref_counts.get(token, 0) + 1

        overlap = 0
        for token, pred_count in pred_counts.items():
            ref_count = ref_counts.get(token, 0)
            overlap += min(pred_count, ref_count)

        if overlap == 0:
            f1_scores.append(0.0)
            continue

        precision = overlap / len(pred_tokens)
        recall = overlap / len(ref_tokens)
        f1_scores.append((2 * precision * recall) / (precision + recall))

    return _mean(f1_scores)


def compute_ndcg(rankings: list[list[int]], k: int = 10) -> float:
    """Compute Normalized Discounted Cumulative Gain."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not rankings:
        return 0.0

    scores: list[float] = []
    for ranking in rankings:
        if not ranking:
            scores.append(0.0)
            continue

        rel = [float(x) for x in ranking]
        dcg = _dcg(rel, k)
        idcg = _dcg(sorted(rel, reverse=True), k)
        scores.append(dcg / idcg if idcg > 0 else 0.0)

    return _mean(scores)


def compute_mrr(rankings: list[list[int]]) -> float:
    """Compute Mean Reciprocal Rank."""
    if not rankings:
        return 0.0

    reciprocal_ranks: list[float] = []
    for ranking in rankings:
        rr = 0.0
        for i, rel in enumerate(ranking):
            if rel > 0:
                rr = 1.0 / (i + 1)
                break
        reciprocal_ranks.append(rr)
    return _mean(reciprocal_ranks)


def evaluate(
    predictions: list[list[int]],
    ground_truth: list[list[int]],
    retrieved_sources: Optional[list[list[str]]] = None,
) -> dict:
    """Comprehensive evaluation with multiple metrics."""
    if len(predictions) != len(ground_truth):
        raise ValueError("predictions and ground_truth must have the same number of queries")

    if not predictions:
        return {
            "num_queries": 0,
            "ndcg@10": 0.0,
            "mrr": 0.0,
            "hit_rate@1": 0.0,
            "hit_rate@3": 0.0,
            "hit_rate@5": 0.0,
            "hit_rate@10": 0.0,
            "precision@1": 0.0,
            "precision@3": 0.0,
            "precision@5": 0.0,
            "precision@10": 0.0,
            "recall@1": 0.0,
            "recall@3": 0.0,
            "recall@5": 0.0,
            "recall@10": 0.0,
            "hit_rate@20": 0.0,
            "hit_rate@50": 0.0,
            "precision@20": 0.0,
            "precision@50": 0.0,
            "recall@20": 0.0,
            "recall@50": 0.0,
            "qa_exact_match@1": 0.0,
        }

    clean_predictions, clean_ground_truth = _prepare_rankings(predictions, ground_truth)
    clean_sources = (
        _prepare_sources(predictions, retrieved_sources)
        if retrieved_sources is not None
        else None
    )

    relevance_rankings: list[list[int]] = []
    for pred_ids, gt_set in zip(clean_predictions, clean_ground_truth):
        relevance_rankings.append([1 if doc_id in gt_set else 0 for doc_id in pred_ids])

    ks = (1, 3, 5, 10, 20, 50)
    metrics: dict[str, float | int] = {
        "num_queries": len(predictions),
        "ndcg@10": compute_ndcg(relevance_rankings, k=10),
        "mrr": compute_mrr(relevance_rankings),
    }

    for k in ks:
        hit_scores: list[float] = []
        precision_scores: list[float] = []
        recall_scores: list[float] = []

        for pred_ids, gt_set in zip(clean_predictions, clean_ground_truth):
            top_k = pred_ids[:k]
            if not gt_set:
                hit_scores.append(0.0)
                precision_scores.append(0.0)
                recall_scores.append(0.0)
                continue

            hit_set = set(top_k).intersection(gt_set)
            hits = len(hit_set)
            hit_scores.append(1.0 if hits > 0 else 0.0)
            # Retrieval precision@k uses a fixed denominator of k.
            precision_scores.append(hits / float(k))
            recall_scores.append(hits / len(gt_set))

        metrics[f"hit_rate@{k}"] = _mean(hit_scores)
        metrics[f"precision@{k}"] = _mean(precision_scores)
        metrics[f"recall@{k}"] = _mean(recall_scores)
        if clean_sources is not None:
            unique_sources = []
            for sources in clean_sources:
                top_k_sources = [src for src in sources[:k] if src]
                unique_sources.append(float(len(set(top_k_sources))))
            metrics[f"unique_sources@{k}"] = _mean(unique_sources)

    # For QA-style retrieval pipelines, top-1 hit is a practical EM proxy.
    metrics["qa_exact_match@1"] = float(metrics["hit_rate@1"])
    return metrics


def evaluate_qa(predictions: list[str], references: list[str]) -> dict:
    """Evaluate generated answers against references."""
    return {
        "num_questions": len(predictions),
        "qa_em": compute_exact_match(predictions, references),
        "qa_f1": compute_token_f1(predictions, references),
    }
