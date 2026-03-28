"""
Build query-level cross-validation folds and reranker training pairs from judged data.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list):
        raise ValueError(f"{path} must be a JSON array")
    rows = [row for row in payload if isinstance(row, dict)]
    if len(rows) != len(payload):
        raise ValueError(f"{path} contains non-object rows")
    return rows


def _group_rows_by_query(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        query_id = str(row.get("query_id", "")).strip()
        if not query_id:
            continue
        grouped[query_id].append(row)
    return dict(grouped)


def _chunk_id(row: dict[str, Any]) -> str:
    if row.get("chunk_id") is not None:
        return str(row["chunk_id"])
    if row.get("chunk_uid"):
        return str(row["chunk_uid"])
    raise ValueError(f"Row is missing chunk identifier: {row}")


def _max_run_score(row: dict[str, Any]) -> float:
    payload = row.get("run_scores", {})
    if not isinstance(payload, dict) or not payload:
        return 0.0
    return max(float(score) for score in payload.values())


def _build_pair_examples(
    rows_by_query: dict[str, list[dict[str, Any]]],
    query_ids: list[str],
    max_negatives_per_positive: int,
    include_weak_positives: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "queries": len(query_ids),
        "positive_rows": 0,
        "negative_rows": 0,
        "pairs": 0,
        "skipped_queries": [],
    }

    for query_id in query_ids:
        rows = rows_by_query.get(query_id, [])
        positives: list[dict[str, Any]] = []
        negatives: list[dict[str, Any]] = []

        for row in rows:
            relevance = row.get("relevance")
            if relevance == 2 or (include_weak_positives and relevance == 1):
                positives.append(row)
            elif relevance == 0:
                negatives.append(row)

        if not positives or not negatives:
            stats["skipped_queries"].append(query_id)
            continue

        negatives.sort(key=_max_run_score, reverse=True)
        stats["positive_rows"] += len(positives)
        stats["negative_rows"] += len(negatives)

        for pos_row in positives:
            chosen_negatives = negatives[: max(1, max_negatives_per_positive)]
            for neg_row in chosen_negatives:
                pairs.append(
                    {
                        "query_id": query_id,
                        "query": pos_row.get("query", ""),
                        "positive_chunk_id": _chunk_id(pos_row),
                        "positive_text": pos_row.get("chunk_text", ""),
                        "positive_source": pos_row.get("source", ""),
                        "positive_section": pos_row.get("section_title", ""),
                        "positive_relevance": int(pos_row.get("relevance", 0)),
                        "negative_chunk_id": _chunk_id(neg_row),
                        "negative_text": neg_row.get("chunk_text", ""),
                        "negative_source": neg_row.get("source", ""),
                        "negative_section": neg_row.get("section_title", ""),
                        "negative_relevance": int(neg_row.get("relevance", 0)),
                        "negative_max_run_score": _max_run_score(neg_row),
                    }
                )

        stats["pairs"] = len(pairs)

    return pairs, stats


def _build_eval_rows(
    rows_by_query: dict[str, list[dict[str, Any]]],
    query_ids: list[str],
) -> list[dict[str, Any]]:
    eval_rows: list[dict[str, Any]] = []
    for query_id in query_ids:
        for row in rows_by_query.get(query_id, []):
            relevance = row.get("relevance")
            if relevance not in (0, 1, 2):
                continue
            eval_rows.append(
                {
                    "query_id": query_id,
                    "query": row.get("query", ""),
                    "chunk_id": _chunk_id(row),
                    "chunk_text": row.get("chunk_text", ""),
                    "source": row.get("source", ""),
                    "section_title": row.get("section_title", ""),
                    "relevance": int(relevance),
                }
            )
    return eval_rows


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=True) + "\n")


def build_cv_folds(
    label_dataset_path: Path,
    output_dir: Path,
    folds: int,
    seed: int,
    max_negatives_per_positive: int,
    include_weak_positives: bool,
) -> dict[str, Any]:
    rows = _load_rows(label_dataset_path)
    judged_rows = [
        row for row in rows
        if row.get("relevance") in (0, 1, 2)
    ]
    rows_by_query = _group_rows_by_query(judged_rows)
    query_ids = sorted(rows_by_query.keys())
    if len(query_ids) < folds:
        raise ValueError(f"Need at least {folds} judged queries, found {len(query_ids)}")

    rng = random.Random(seed)
    shuffled_query_ids = list(query_ids)
    rng.shuffle(shuffled_query_ids)

    fold_buckets: list[list[str]] = [[] for _ in range(folds)]
    for idx, query_id in enumerate(shuffled_query_ids):
        fold_buckets[idx % folds].append(query_id)

    manifest: dict[str, Any] = {
        "input": str(label_dataset_path),
        "folds": folds,
        "seed": seed,
        "include_weak_positives": include_weak_positives,
        "max_negatives_per_positive": max_negatives_per_positive,
        "num_judged_queries": len(query_ids),
        "num_judged_rows": len(judged_rows),
        "folds_detail": [],
    }

    for fold_idx, eval_query_ids in enumerate(fold_buckets, start=1):
        train_query_ids = [qid for qid in shuffled_query_ids if qid not in set(eval_query_ids)]
        fold_dir = output_dir / f"fold_{fold_idx}"

        train_pairs, train_stats = _build_pair_examples(
            rows_by_query=rows_by_query,
            query_ids=train_query_ids,
            max_negatives_per_positive=max_negatives_per_positive,
            include_weak_positives=include_weak_positives,
        )
        eval_rows = _build_eval_rows(rows_by_query=rows_by_query, query_ids=eval_query_ids)

        split_manifest = {
            "fold": fold_idx,
            "train_query_ids": train_query_ids,
            "eval_query_ids": eval_query_ids,
            "train_stats": train_stats,
            "eval_rows": len(eval_rows),
        }

        _write_json(fold_dir / "split.json", split_manifest)
        _write_jsonl(fold_dir / "train_pairs.jsonl", train_pairs)
        _write_jsonl(fold_dir / "eval_rows.jsonl", eval_rows)

        manifest["folds_detail"].append(
            {
                "fold": fold_idx,
                "train_queries": len(train_query_ids),
                "eval_queries": len(eval_query_ids),
                "train_pairs": len(train_pairs),
                "eval_rows": len(eval_rows),
                "train_query_ids": train_query_ids,
                "eval_query_ids": eval_query_ids,
            }
        )

    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build query-level reranker CV folds from judged label data.")
    parser.add_argument(
        "--label-dataset",
        default="evaluation/label_dataset.json",
        help="Path to judged label dataset JSON",
    )
    parser.add_argument(
        "--output-dir",
        default="data/training/reranker_cv",
        help="Output directory for fold data",
    )
    parser.add_argument("--folds", type=int, default=5, help="Number of cross-validation folds")
    parser.add_argument("--seed", type=int, default=13, help="Random seed for deterministic query splits")
    parser.add_argument(
        "--max-negatives-per-positive",
        type=int,
        default=3,
        help="Maximum hard negatives paired with each positive example",
    )
    parser.add_argument(
        "--include-weak-positives",
        action="store_true",
        help="Treat relevance=1 rows as additional positive training examples",
    )
    args = parser.parse_args()

    manifest = build_cv_folds(
        label_dataset_path=Path(args.label_dataset),
        output_dir=Path(args.output_dir),
        folds=args.folds,
        seed=args.seed,
        max_negatives_per_positive=args.max_negatives_per_positive,
        include_weak_positives=args.include_weak_positives,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
