from __future__ import annotations

import argparse
from pathlib import Path

from evaluation.qrels_workflow import (
    build_retrieval_context,
    existing_judgments_from_qrels,
    pool_query_candidates,
    write_label_dataset,
)
from evaluation.trec_io import load_queries


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a labeling dataset for qrels generation.")
    parser.add_argument("--queries", default="evaluation/queries.json", help="Path to qid-keyed queries JSON")
    parser.add_argument("--manifest", default="data/processed/runs/latest_manifest.json", help="Path to ingestion manifest")
    parser.add_argument("--output", default="evaluation/label_dataset.json", help="Path to output labeling dataset")
    parser.add_argument("--existing-qrels", help="Optional existing qrels.txt to prefill judgments")
    parser.add_argument("--pool-top-k", type=int, default=20, help="Pooling depth per retriever")
    parser.add_argument(
        "--pool-runs",
        nargs="+",
        default=["dense", "sparse", "hybrid", "rerank"],
        choices=["dense", "sparse", "hybrid", "rerank"],
        help="Retrievers used for pooling",
    )
    parser.add_argument("--rerank-candidate-k", type=int, default=30, help="Candidate depth before reranking")
    parser.add_argument("--rerank-base-strategy", default="hybrid", choices=["dense", "hybrid"], help="Base retriever for rerank candidates")
    parser.add_argument("--app-config", default="configs/app.yaml", help="Path to app config")
    parser.add_argument("--model-config", default="configs/model.yaml", help="Path to model config")
    parser.add_argument("--embedding-model", help="Override embedding model")
    parser.add_argument("--reranker-model", help="Override reranker model")
    args = parser.parse_args()

    queries = load_queries(args.queries)
    context = build_retrieval_context(
        manifest_path=args.manifest,
        app_config_path=args.app_config,
        model_config_path=args.model_config,
        embedding_model_override=args.embedding_model,
        reranker_model_override=args.reranker_model,
    )
    chunks_by_id = context["chunks_by_id"]
    existing = existing_judgments_from_qrels(args.existing_qrels) if args.existing_qrels else {}

    rows: list[dict[str, object]] = []
    for qid, query in queries.items():
        pooled = pool_query_candidates(
            query=query,
            top_k=args.pool_top_k,
            context=context,
            include_runs=list(args.pool_runs),
            rerank_candidate_k=args.rerank_candidate_k,
            rerank_base_strategy=args.rerank_base_strategy,
        )
        source_runs_by_chunk: dict[str, list[str]] = {}
        scores_by_chunk: dict[str, dict[str, float]] = {}
        for run_name, ranked_docs in pooled.items():
            for chunk_id, score in ranked_docs:
                source_runs_by_chunk.setdefault(chunk_id, []).append(run_name)
                scores_by_chunk.setdefault(chunk_id, {})[run_name] = float(score)

        for chunk_id in sorted(source_runs_by_chunk.keys(), key=lambda value: int(value)):
            chunk = chunks_by_id.get(chunk_id)
            if chunk is None:
                continue
            rows.append(
                {
                    "query_id": qid,
                    "query": query,
                    "chunk_id": int(chunk_id),
                    "chunk_uid": chunk.get("chunk_uid"),
                    "source": chunk.get("source"),
                    "section_title": chunk.get("section_title") or chunk.get("section") or "",
                    "chunk_text": chunk.get("text", ""),
                    "relevance": existing.get((qid, chunk_id)),
                    "pooled_from": source_runs_by_chunk.get(chunk_id, []),
                    "run_scores": scores_by_chunk.get(chunk_id, {}),
                }
            )

    output_path = Path(args.output)
    write_label_dataset(output_path, rows)
    print(f"Wrote labeling dataset: {output_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
