from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Iterable

from evaluation.trec_io import load_qrels, load_run

DEFAULT_METRICS = [
    "map",
    "ndcg_cut.10",
    "recall.10",
    "recall.50",
    "P.1",
    "P.3",
    "P.5",
    "P.10",
    "recip_rank",
]


def _mean(values: Iterable[float]) -> float:
    materialized = list(values)
    if not materialized:
        return 0.0
    return float(sum(materialized) / len(materialized))


def _metric_key_for_pytrec(metric: str) -> str:
    return metric.replace(".", "_")


def _dcg(relevances: list[int], k: int) -> float:
    score = 0.0
    for rank, rel in enumerate(relevances[:k], start=1):
        if rel <= 0:
            continue
        score += (2**rel - 1) / math.log2(rank + 1)
    return score


def _sorted_run_docs(run_docs: dict[str, float]) -> list[tuple[str, float]]:
    return sorted(run_docs.items(), key=lambda item: (-float(item[1]), item[0]))


def _average_precision(sorted_docs: list[tuple[str, float]], qrels: dict[str, int]) -> float:
    relevant_docs = {doc_id for doc_id, rel in qrels.items() if int(rel) > 0}
    if not relevant_docs:
        return 0.0
    hit_count = 0
    precision_sum = 0.0
    for rank, (doc_id, _) in enumerate(sorted_docs, start=1):
        if doc_id in relevant_docs:
            hit_count += 1
            precision_sum += hit_count / rank
    return precision_sum / len(relevant_docs)


def _precision_at_k(sorted_docs: list[tuple[str, float]], qrels: dict[str, int], k: int) -> float:
    relevant_docs = {doc_id for doc_id, rel in qrels.items() if int(rel) > 0}
    if k <= 0:
        return 0.0
    top_k = [doc_id for doc_id, _ in sorted_docs[:k]]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_docs)
    return hits / k


def _recall_at_k(sorted_docs: list[tuple[str, float]], qrels: dict[str, int], k: int) -> float:
    relevant_docs = {doc_id for doc_id, rel in qrels.items() if int(rel) > 0}
    if not relevant_docs:
        return 0.0
    top_k = [doc_id for doc_id, _ in sorted_docs[:k]]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_docs)
    return hits / len(relevant_docs)


def _ndcg_cut_at_k(sorted_docs: list[tuple[str, float]], qrels: dict[str, int], k: int) -> float:
    predicted_rels = [int(qrels.get(doc_id, 0)) for doc_id, _ in sorted_docs[:k]]
    ideal_rels = sorted((int(rel) for rel in qrels.values() if int(rel) > 0), reverse=True)
    dcg = _dcg(predicted_rels, k=k)
    idcg = _dcg(ideal_rels, k=k)
    return dcg / idcg if idcg > 0 else 0.0


def _reciprocal_rank(sorted_docs: list[tuple[str, float]], qrels: dict[str, int]) -> float:
    for rank, (doc_id, _) in enumerate(sorted_docs, start=1):
        if int(qrels.get(doc_id, 0)) > 0:
            return 1.0 / rank
    return 0.0


def _evaluate_with_fallback(
    qrels: dict[str, dict[str, int]],
    run: dict[str, dict[str, float]],
    metrics: list[str],
) -> dict[str, float]:
    per_metric: dict[str, list[float]] = {metric: [] for metric in metrics}
    for qid, query_qrels in qrels.items():
        sorted_docs = _sorted_run_docs(run.get(qid, {}))
        for metric in metrics:
            if metric == "map":
                per_metric[metric].append(_average_precision(sorted_docs, query_qrels))
                continue
            if metric == "recip_rank":
                per_metric[metric].append(_reciprocal_rank(sorted_docs, query_qrels))
                continue
            if metric.startswith("P."):
                k = int(metric.split(".", 1)[1])
                per_metric[metric].append(_precision_at_k(sorted_docs, query_qrels, k))
                continue
            if metric.startswith("recall."):
                k = int(metric.split(".", 1)[1])
                per_metric[metric].append(_recall_at_k(sorted_docs, query_qrels, k))
                continue
            if metric.startswith("ndcg_cut."):
                k = int(metric.split(".", 1)[1])
                per_metric[metric].append(_ndcg_cut_at_k(sorted_docs, query_qrels, k))
                continue
            raise ValueError(f"Unsupported metric in fallback evaluator: {metric}")
    return {metric: _mean(values) for metric, values in per_metric.items()}


def _evaluate_run(
    qrels: dict[str, dict[str, int]],
    run: dict[str, dict[str, float]],
    metrics: list[str],
) -> tuple[str, dict[str, float]]:
    try:
        import pytrec_eval  # type: ignore
    except Exception:
        return "fallback", _evaluate_with_fallback(qrels, run, metrics)

    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {_metric_key_for_pytrec(metric) for metric in metrics})
    per_query = evaluator.evaluate(run)
    aggregate: dict[str, float] = {}
    for metric in metrics:
        pytrec_key = _metric_key_for_pytrec(metric)
        aggregate[metric] = _mean(
            float(per_query.get(qid, {}).get(pytrec_key, 0.0))
            for qid in qrels.keys()
        )
    return "pytrec_eval", aggregate


def _discover_runs(run_dir: Path) -> list[Path]:
    run_paths = sorted(run_dir.glob("run_*.txt"))
    if not run_paths:
        raise ValueError(f"No run_*.txt files found in {run_dir}")
    return run_paths


def _compute_deltas(baseline: dict[str, float], compare: dict[str, float]) -> dict[str, float]:
    return {
        metric: float(compare[metric]) - float(baseline[metric])
        for metric in baseline.keys()
        if metric in compare
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TREC run files against qrels.")
    parser.add_argument("--qrels", default="evaluation/qrels.txt", help="Path to qrels.txt")
    parser.add_argument("--run", action="append", help="Specific run file path. Repeat for multiple runs.")
    parser.add_argument("--run-dir", default="evaluation", help="Auto-discover run_*.txt when --run is not provided")
    parser.add_argument("--output", default="evaluation/report.json", help="Path to evaluation report JSON")
    parser.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS, help="Metrics to compute")
    args = parser.parse_args()

    qrels = load_qrels(args.qrels)
    run_paths = [Path(path) for path in args.run] if args.run else _discover_runs(Path(args.run_dir))

    backend_used = None
    run_reports: dict[str, dict[str, float]] = {}
    for run_path in run_paths:
        run_name = run_path.stem.replace("run_", "", 1)
        run = load_run(run_path)
        backend, metrics = _evaluate_run(qrels=qrels, run=run, metrics=args.metrics)
        backend_used = backend_used or backend
        run_reports[run_name] = metrics

    comparison = None
    if len(run_reports) > 1:
        ordered_names = list(run_reports.keys())
        baseline_name = ordered_names[0]
        baseline_metrics = run_reports[baseline_name]
        comparison = {
            "baseline_run": baseline_name,
            "metrics_deltas": {
                f"{run_name}_minus_{baseline_name}": _compute_deltas(baseline_metrics, run_reports[run_name])
                for run_name in ordered_names[1:]
            },
        }

    report = {
        "run_metadata": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "backend": backend_used or "fallback",
            "qrels_path": str(Path(args.qrels)),
            "run_paths": [str(path) for path in run_paths],
            "metrics": args.metrics,
            "num_queries": len(qrels),
        },
        "runs": run_reports,
    }
    if comparison is not None:
        report["comparison"] = comparison

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=True, indent=2)

    print(json.dumps(report, ensure_ascii=True, indent=2))
    print(f"Saved report: {output_path}")


if __name__ == "__main__":
    main()
