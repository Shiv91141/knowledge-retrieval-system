"""
Run retrieval and QA evaluation and write a report artifact.

Expected retrieval run file format (qid-keyed):
{
  "queries": {"q1": "question text"},
  "ground_truth": {"q1": [1, 2]},
  "predictions": {"q1": [2, 8, 9]},
  "retrieved_sources": {"q1": ["doc_a", "doc_b", "doc_c"]},
  "metadata": {...}
}
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from training.evaluate import evaluate, evaluate_qa


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _extract_qa_payload(payload: Any) -> tuple[list[str], list[str]]:
    if isinstance(payload, dict):
        return payload.get("predictions", []), payload.get("references", [])
    raise ValueError("QA file must be JSON object with predictions and references")


def _parse_named_run(arg: str) -> tuple[str, Path]:
    if "=" not in arg:
        raise ValueError(f"Invalid --retrieval-run value '{arg}'. Expected format: name=path")
    name, path = arg.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise ValueError(f"Invalid --retrieval-run value '{arg}'. Expected non-empty name and path")
    return name, Path(path)


def _build_runs_from_eval_dir(eval_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    if not eval_dir.exists():
        raise ValueError(f"Eval directory not found: {eval_dir}")

    queries_path = eval_dir / "queries.json"
    ground_truth_path = eval_dir / "ground_truth.json"
    if not queries_path.exists() or not ground_truth_path.exists():
        raise ValueError(
            f"Expected files missing in {eval_dir}: queries.json and ground_truth.json are required"
        )

    queries = _load_json(queries_path)
    ground_truth = _load_json(ground_truth_path)
    if not isinstance(queries, dict) or not isinstance(ground_truth, dict):
        raise ValueError("queries.json and ground_truth.json must be qid-keyed JSON objects")
    if set(queries.keys()) != set(ground_truth.keys()):
        raise ValueError("queries.json and ground_truth.json must contain identical query IDs")

    runs: list[tuple[str, dict[str, Any]]] = []
    for predictions_path in sorted(eval_dir.glob("predictions_*.json")):
        run_name = predictions_path.stem.replace("predictions_", "", 1).strip()
        if not run_name:
            continue
        predictions = _load_json(predictions_path)
        if not isinstance(predictions, dict):
            raise ValueError(f"{predictions_path} must be a qid-keyed JSON object")
        if set(predictions.keys()) != set(ground_truth.keys()):
            raise ValueError(
                f"{predictions_path} query IDs must exactly match ground_truth.json query IDs"
            )
        payload = {
            "queries": queries,
            "ground_truth": ground_truth,
            "predictions": predictions,
            "metadata": {
                "predictions_file": str(predictions_path),
            },
        }
        runs.append((run_name, payload))

    if not runs:
        raise ValueError(f"No predictions_*.json files found in {eval_dir}")
    return runs


def _normalize_retrieval_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Retrieval payload must be a JSON object")

    predictions = payload.get("predictions")
    ground_truth = payload.get("ground_truth")
    if not isinstance(predictions, dict) or not isinstance(ground_truth, dict):
        raise ValueError("Retrieval payload must use qid-keyed dicts for predictions and ground_truth")

    pred_qids = set(predictions.keys())
    gt_qids = set(ground_truth.keys())
    if pred_qids != gt_qids:
        missing_in_predictions = sorted(gt_qids - pred_qids)
        missing_in_ground_truth = sorted(pred_qids - gt_qids)
        raise ValueError(
            "Query IDs mismatch between predictions and ground_truth. "
            f"Missing in predictions: {missing_in_predictions}; "
            f"missing in ground_truth: {missing_in_ground_truth}"
        )
    ordered_qids = list(predictions.keys())

    queries_raw = payload.get("queries", {})
    sources_raw = payload.get("retrieved_sources", {})

    queries: list[str] = []
    for qid in ordered_qids:
        if isinstance(queries_raw, dict):
            queries.append(str(queries_raw.get(qid, "")))
        else:
            queries.append("")

    retrieved_sources: list[list[str]] | None = None
    if isinstance(sources_raw, dict) and sources_raw:
        retrieved_sources = [
            [str(x) for x in (sources_raw.get(qid, []) or [])]
            for qid in ordered_qids
        ]

    return {
        "query_ids": [str(qid) for qid in ordered_qids],
        "queries": queries,
        "predictions": [[int(x) for x in predictions.get(qid, [])] for qid in ordered_qids],
        "ground_truth": [[int(x) for x in ground_truth.get(qid, [])] for qid in ordered_qids],
        "retrieved_sources": retrieved_sources,
        "metadata": payload.get("metadata", {}),
    }


def _build_query_diagnostics(
    predictions: list[list[int]],
    ground_truth: list[list[int]],
    queries: list[str],
    query_ids: list[str],
    retrieved_sources: list[list[str]] | None,
) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    for i, (pred_ids, gt_ids) in enumerate(zip(predictions, ground_truth)):
        gt_set = set(int(x) for x in gt_ids)
        first_rank = None
        relevant_ranks: list[int] = []
        for rank, doc_id in enumerate(pred_ids, start=1):
            if int(doc_id) in gt_set:
                relevant_ranks.append(rank)
                if first_rank is None:
                    first_rank = rank

        if first_rank is None:
            failure_tag = "not_found"
        elif first_rank > 3:
            failure_tag = "found_low_rank"
        else:
            failure_tag = "ok"

        top_sources = (retrieved_sources[i][:10] if retrieved_sources and i < len(retrieved_sources) else [])
        if top_sources:
            source_counts: dict[str, int] = {}
            for src in top_sources:
                source_counts[src] = source_counts.get(src, 0) + 1
            if max(source_counts.values()) >= 4 and failure_tag != "ok":
                failure_tag = "wrong_source_dominance"

        diagnostics.append(
            {
                "query_id": query_ids[i] if i < len(query_ids) else f"q_{i}",
                "query": queries[i] if i < len(queries) else "",
                "top_predictions": pred_ids[:10],
                "top_sources": top_sources,
                "ground_truth": list(gt_set),
                "first_relevant_rank": first_rank,
                "relevant_ranks": relevant_ranks,
                "failure_tag": failure_tag,
            }
        )
    return diagnostics


def _evaluate_retrieval_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = _normalize_retrieval_payload(payload)
    predictions = normalized["predictions"]
    ground_truth = normalized["ground_truth"]
    retrieved_sources = normalized.get("retrieved_sources")
    metrics = evaluate(predictions, ground_truth, retrieved_sources=retrieved_sources)
    diagnostics = _build_query_diagnostics(
        predictions=predictions,
        ground_truth=ground_truth,
        queries=normalized.get("queries", []),
        query_ids=normalized.get("query_ids", []),
        retrieved_sources=retrieved_sources,
    )
    return {
        "metrics": metrics,
        "diagnostics": diagnostics,
        "metadata": normalized.get("metadata", {}),
    }


def _compute_delta(base: dict[str, Any], compare: dict[str, Any]) -> dict[str, float]:
    delta: dict[str, float] = {}
    for key, value in base.items():
        other = compare.get(key)
        if isinstance(value, (int, float)) and isinstance(other, (int, float)):
            delta[key] = float(other) - float(value)
    return delta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run retrieval/QA evaluation for dense vs hybrid runs.")
    parser.add_argument("--eval-dir", help="Standard eval directory (queries.json, ground_truth.json, predictions_*.json)")
    parser.add_argument(
        "--retrieval-run",
        action="append",
        help="Named retrieval run in format name=path. Repeat for comparison.",
    )
    parser.add_argument("--qa-file", help="Optional JSON with predictions and references")
    parser.add_argument("--output", default="experiments/reports/evaluation.json", help="Report output path")
    parser.add_argument("--manifest", help="Optional index manifest path for run metadata")
    parser.add_argument("--strategy", help="Optional top-level strategy label for metadata")
    args = parser.parse_args()

    manifest_meta: dict[str, Any] = {}
    if args.manifest:
        manifest_path = Path(args.manifest)
        if manifest_path.exists():
            try:
                manifest_payload = _load_json(manifest_path)
                if isinstance(manifest_payload, dict):
                    manifest_meta = {
                        "manifest_run_id": manifest_payload.get("run_id", ""),
                        "manifest_config": manifest_payload.get("config", {}),
                    }
            except Exception:
                manifest_meta = {"manifest_run_id": "", "manifest_config": {}}

    report: dict[str, Any] = {
        "run_metadata": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "strategy": args.strategy or "",
            "manifest": args.manifest or "",
            **manifest_meta,
        }
    }

    if args.eval_dir:
        runs_from_dir = _build_runs_from_eval_dir(Path(args.eval_dir))
        runs: list[tuple[str, Any]] = runs_from_dir
    else:
        if not args.retrieval_run:
            raise ValueError("Provide either --eval-dir or at least one --retrieval-run")
        runs = [_parse_named_run(item) for item in args.retrieval_run]

    eval_by_run: dict[str, Any] = {}
    for run_name, run_source in runs:
        payload = _load_json(run_source) if isinstance(run_source, Path) else run_source
        eval_by_run[run_name] = _evaluate_retrieval_payload(payload)
    report["retrieval_runs"] = eval_by_run

    if len(runs) == 1:
        report["retrieval"] = eval_by_run[runs[0][0]]
    else:
        baseline_name = runs[0][0]
        baseline_metrics = eval_by_run[baseline_name]["metrics"]
        deltas: dict[str, Any] = {}
        for run_name, _ in runs[1:]:
            deltas[f"{run_name}_minus_{baseline_name}"] = _compute_delta(
                baseline_metrics,
                eval_by_run[run_name]["metrics"],
            )
        report["comparison"] = {
            "baseline_run": baseline_name,
            "metrics_deltas": deltas,
        }

    if args.qa_file:
        qa_payload = _load_json(Path(args.qa_file))
        qa_preds, qa_refs = _extract_qa_payload(qa_payload)
        report["qa"] = evaluate_qa(qa_preds, qa_refs)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=True, indent=2)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    print(f"Saved report: {output_path}")


if __name__ == "__main__":
    main()
