from __future__ import annotations

import argparse
from pathlib import Path

from evaluation.qrels_workflow import labels_to_qrels


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert labeled JSON dataset to TREC qrels format.")
    parser.add_argument("--labels", default="evaluation/label_dataset.json", help="Path to labeled dataset JSON")
    parser.add_argument("--output", default="evaluation/qrels.txt", help="Path to qrels output file")
    parser.add_argument(
        "--min-relevance",
        type=int,
        default=0,
        help="Minimum relevance to keep in qrels output",
    )
    args = parser.parse_args()

    written = labels_to_qrels(
        labels_path=Path(args.labels),
        output_path=Path(args.output),
        min_relevance=args.min_relevance,
    )
    print(f"Wrote qrels: {args.output} ({written} judgments)")


if __name__ == "__main__":
    main()
