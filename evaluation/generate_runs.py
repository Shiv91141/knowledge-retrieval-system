from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    import yaml
except Exception:  # pragma: no cover - optional dependency guard
    yaml = None

from evaluation.trec_io import load_queries, write_run
from retrieval.embedder import EmbedderModel
from retrieval.lexical_retriever import BM25Retriever
from retrieval.reranker import CrossEncoderReranker, rerank_scored_documents
from retrieval.retrieve import (
    retrieve_rerank_candidates,
    retrieve_top_k,
    set_lexical_retriever,
    set_vector_store,
)
from retrieval.vector_store import VectorStore


def _normalize_manifest_artifact_path(path: str | Path) -> str:
    return str(Path(str(path).replace("\\", "/")))


def _read_yaml(path: str | Path) -> dict[str, Any]:
    if yaml is None:
        return {}
    file_path = Path(path)
    if not file_path.exists():
        return {}
    with file_path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    return payload if isinstance(payload, dict) else {}


def _load_manifest(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"{file_path} must be a JSON object")
    return payload


def _apply_source_cap(
    results: list[tuple[Any, float]],
    k: int,
    source_max_chunks: int,
) -> list[tuple[Any, float]]:
    if source_max_chunks <= 0:
        return results[:k]
    selected: list[tuple[Any, float]] = []
    source_counts: dict[str, int] = {}
    overflow: list[tuple[Any, float]] = []
    for doc, score in results:
        source = doc.get("source", "unknown") if isinstance(doc, dict) else "unknown"
        current = source_counts.get(source, 0)
        if current < source_max_chunks:
            selected.append((doc, score))
            source_counts[source] = current + 1
        else:
            overflow.append((doc, score))
        if len(selected) >= k:
            return selected
    for item in overflow:
        selected.append(item)
        if len(selected) >= k:
            break
    return selected[:k]


def _results_to_ranked_docs(
    results: list[tuple[Any, float]],
    k: int,
) -> list[tuple[str, float]]:
    ranked_docs: list[tuple[str, float]] = []
    seen_doc_ids: set[str] = set()
    for doc, score in results:
        doc_id = None
        if isinstance(doc, dict):
            if doc.get("global_chunk_id") is not None:
                doc_id = str(doc["global_chunk_id"])
            elif doc.get("chunk_uid"):
                doc_id = str(doc["chunk_uid"])
        if doc_id is None:
            continue
        if doc_id in seen_doc_ids:
            continue
        seen_doc_ids.add(doc_id)
        ranked_docs.append((doc_id, float(score)))
        if len(ranked_docs) >= k:
            break
    return ranked_docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate TREC run files for retrieval systems.")
    parser.add_argument("--queries", default="evaluation/queries.json", help="Path to qid-keyed queries JSON")
    parser.add_argument(
        "--manifest",
        default="data/processed/runs/latest_manifest.json",
        help="Path to ingestion manifest",
    )
    parser.add_argument("--output-dir", default="evaluation", help="Directory to write run files")
    parser.add_argument("--top-k", type=int, default=10, help="Final ranked docs per query")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=["dense", "sparse", "hybrid", "rerank"],
        choices=["dense", "sparse", "hybrid", "rerank"],
        help="Run types to generate",
    )
    parser.add_argument(
        "--rerank-candidate-k",
        type=int,
        default=50,
        help="Final reranker candidate cap after pooling and deduplication",
    )
    parser.add_argument(
        "--rerank-dense-k",
        type=int,
        default=30,
        help="Dense retrieval depth used to build the reranker candidate pool",
    )
    parser.add_argument(
        "--rerank-sparse-k",
        type=int,
        default=30,
        help="Sparse retrieval depth used to build the reranker candidate pool",
    )
    parser.add_argument("--app-config", default="configs/app.yaml", help="Path to app config")
    parser.add_argument("--model-config", default="configs/model.yaml", help="Path to model config")
    parser.add_argument("--embedding-model", help="Override embedding model")
    parser.add_argument("--reranker-model", help="Override reranker model")
    args = parser.parse_args()

    queries = load_queries(args.queries)
    manifest = _load_manifest(args.manifest)
    app_config = _read_yaml(args.app_config)
    model_config = _read_yaml(args.model_config)

    retrieval_cfg = app_config.get("retrieval", {}) if isinstance(app_config.get("retrieval"), dict) else {}
    candidate_multiplier = int(retrieval_cfg.get("candidate_multiplier", 5))
    term_boost = float(retrieval_cfg.get("dense_term_boost", 0.25))
    source_max_chunks = int(retrieval_cfg.get("source_max_chunks", 2))
    rrf_k = int(retrieval_cfg.get("rrf_k", 60))

    index_path = manifest.get("artifacts", {}).get("index_path")
    if not index_path:
        raise ValueError("Manifest does not contain artifacts.index_path")
    index_path = _normalize_manifest_artifact_path(index_path)

    store = VectorStore()
    store.load_index(index_path)
    set_vector_store(store)

    lexical = BM25Retriever()
    lexical.fit(store.documents)
    set_lexical_retriever(lexical)

    embedding_model = args.embedding_model or manifest.get("config", {}).get("embedding_model")
    if not embedding_model:
        embedding_model = model_config.get("embedder", {}).get("model_name", "sentence-transformers/all-MiniLM-L6-v2")
    embedder = EmbedderModel(model_name=str(embedding_model))

    reranker = None
    if "rerank" in args.runs:
        reranker_model = args.reranker_model or model_config.get("reranker", {}).get("model_name", "cross-encoder/ms-marco-MiniLM-L-12-v2")
        reranker = CrossEncoderReranker(model_name=str(reranker_model))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    generated: dict[str, str] = {}
    for run_name in args.runs:
        run_payload: dict[str, list[tuple[str, float]]] = {}
        for qid, query in queries.items():
            query_embedding = embedder.embed(query)

            if run_name == "dense":
                results = retrieve_top_k(
                    query_embedding=query_embedding,
                    query_text=query,
                    k=args.top_k,
                    strategy="dense",
                    candidate_multiplier=candidate_multiplier,
                    term_boost=term_boost,
                    source_max_chunks=source_max_chunks,
                    rrf_k=rrf_k,
                    vector_store=store,
                    lexical_retriever=lexical,
                )
                run_payload[qid] = _results_to_ranked_docs(results, k=args.top_k)
                continue

            if run_name == "sparse":
                sparse_results = lexical.search(query, k=max(args.top_k, args.top_k * max(candidate_multiplier, 1)))
                sparse_results = _apply_source_cap(sparse_results, k=args.top_k, source_max_chunks=source_max_chunks)
                run_payload[qid] = _results_to_ranked_docs(sparse_results, k=args.top_k)
                continue

            if run_name == "hybrid":
                results = retrieve_top_k(
                    query_embedding=query_embedding,
                    query_text=query,
                    k=args.top_k,
                    strategy="hybrid",
                    candidate_multiplier=candidate_multiplier,
                    term_boost=term_boost,
                    source_max_chunks=source_max_chunks,
                    rrf_k=rrf_k,
                    vector_store=store,
                    lexical_retriever=lexical,
                )
                run_payload[qid] = _results_to_ranked_docs(results, k=args.top_k)
                continue

            if run_name == "rerank":
                if reranker is None:
                    raise ValueError("Reranker was not initialized")
                candidates = retrieve_rerank_candidates(
                    query_embedding=query_embedding,
                    query_text=query,
                    dense_k=args.rerank_dense_k,
                    sparse_k=args.rerank_sparse_k,
                    max_candidates=args.rerank_candidate_k,
                    term_boost=term_boost,
                    rrf_k=rrf_k,
                    vector_store=store,
                    lexical_retriever=lexical,
                )
                reranked = rerank_scored_documents(
                    query=query,
                    results=candidates,
                    reranker=reranker,
                    top_k=args.top_k,
                )
                run_payload[qid] = _results_to_ranked_docs(
                    [(doc, final_score) for doc, final_score, _, _ in reranked],
                    k=args.top_k,
                )
                continue

            raise ValueError(f"Unsupported run type: {run_name}")

        output_path = output_dir / f"run_{run_name}.txt"
        write_run(output_path, run_payload, run_name=run_name)
        generated[run_name] = str(output_path)

    print(json.dumps({"generated_runs": generated, "num_queries": len(queries)}, indent=2))


if __name__ == "__main__":
    main()
