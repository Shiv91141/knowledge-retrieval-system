"""
Run retrieval and QA evaluation and write a report artifact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from training.evaluate import evaluate, evaluate_qa


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _extract_retrieval_payload(payload: Any) -> tuple[list[list[int]], list[list[int]]]:
    if isinstance(payload, dict):
        return payload.get("predictions", []), payload.get("ground_truth", [])
    raise ValueError("Retrieval file must be JSON object with predictions and ground_truth")


def _extract_qa_payload(payload: Any) -> tuple[list[str], list[str]]:
    if isinstance(payload, dict):
        return payload.get("predictions", []), payload.get("references", [])
    raise ValueError("QA file must be JSON object with predictions and references")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase-1 evaluation.")
    parser.add_argument("--retrieval-file", required=True, help="JSON with predictions and ground_truth")
    parser.add_argument("--qa-file", help="Optional JSON with predictions and references")
    parser.add_argument("--output", default="experiments/reports/phase1_eval.json", help="Report output path")
    args = parser.parse_args()

    retrieval_payload = _load_json(Path(args.retrieval_file))
    predictions, ground_truth = _extract_retrieval_payload(retrieval_payload)
    report = {"retrieval": evaluate(predictions, ground_truth)}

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
