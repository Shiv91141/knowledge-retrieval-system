"""
Run baseline retrieval + generation outside the API server.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    import yaml
except Exception:  # pragma: no cover - optional dependency guard
    yaml = None

from generation.generate_answer import generate_answer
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


def _load_manifest(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _read_yaml(path: str) -> dict[str, Any]:
    if yaml is None:
        return {}
    cfg_path = Path(path)
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    return payload if isinstance(payload, dict) else {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline RAG query against a built index.")
    parser.add_argument("--query", required=True, help="User query")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k retrieval")
    parser.add_argument(
        "--manifest",
        default="data/processed/runs/latest_manifest.json",
        help="Path to ingestion manifest",
    )
    parser.add_argument("--embedding-model", help="Embedding model name (defaults to manifest config)")
    parser.add_argument("--strategy", default="hybrid", choices=["dense", "hybrid"], help="Retrieval strategy")
    parser.add_argument("--use-reranker", action="store_true", help="Apply cross-encoder reranking")
    parser.add_argument("--reranker-model", help="Reranker model name (defaults to configs/model.yaml)")
    parser.add_argument(
        "--reranker-top-k",
        type=int,
        default=50,
        help="Final reranker candidate cap after pooling and deduplication",
    )
    parser.add_argument(
        "--reranker-dense-k",
        type=int,
        default=30,
        help="Dense retrieval depth used to build the reranker candidate pool",
    )
    parser.add_argument(
        "--reranker-sparse-k",
        type=int,
        default=30,
        help="Sparse retrieval depth used to build the reranker candidate pool",
    )
    parser.add_argument("--model-config", default="configs/model.yaml", help="Path to model config yaml")
    args = parser.parse_args()

    manifest = _load_manifest(Path(args.manifest))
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

    embedding_model = args.embedding_model or manifest.get("config", {}).get("embedding_model", "all-MiniLM-L6-v2")
    embedder = EmbedderModel(model_name=str(embedding_model))
    query_embedding = embedder.embed(args.query)
    retrieval_k = args.top_k
    results = retrieve_top_k(query_embedding, query_text=args.query, k=retrieval_k, strategy=args.strategy)

    model_cfg = _read_yaml(args.model_config)
    reranker_cfg = model_cfg.get("reranker", {}) if isinstance(model_cfg.get("reranker"), dict) else {}
    default_reranker_model = str(reranker_cfg.get("model_name", "cross-encoder/ms-marco-MiniLM-L-12-v2"))
    reranker_model = args.reranker_model or default_reranker_model

    reranked_results = None
    if args.use_reranker:
        reranker = CrossEncoderReranker(model_name=reranker_model)
        rerank_candidates = retrieve_rerank_candidates(
            query_embedding=query_embedding,
            query_text=args.query,
            dense_k=args.reranker_dense_k,
            sparse_k=args.reranker_sparse_k,
            max_candidates=args.reranker_top_k,
            term_boost=0.25,
            rrf_k=60,
            vector_store=store,
            lexical_retriever=lexical,
        )
        reranked_results = rerank_scored_documents(
            query=args.query,
            results=rerank_candidates,
            reranker=reranker,
            top_k=args.top_k,
        )

    context_parts: list[str] = []
    payload = []
    final_results = (
        [(doc, final_score, retrieval_score, reranker_score) for doc, final_score, retrieval_score, reranker_score in reranked_results]
        if reranked_results is not None
        else [(doc, score, None, None) for doc, score in results[: args.top_k]]
    )

    for doc, score, retrieval_score, reranker_score in final_results:
        text = doc.get("text", "") if isinstance(doc, dict) else str(doc)
        source = doc.get("source", "unknown") if isinstance(doc, dict) else "unknown"
        chunk_id = doc.get("chunk_id") if isinstance(doc, dict) else None
        global_chunk_id = doc.get("global_chunk_id") if isinstance(doc, dict) else None
        chunk_uid = doc.get("chunk_uid") if isinstance(doc, dict) else None
        payload.append(
            {
                "source": source,
                "score": score,
                "content": text,
                "chunk_id": chunk_id,
                "global_chunk_id": global_chunk_id,
                "chunk_uid": chunk_uid,
                "retrieval_score": retrieval_score,
                "reranker_score": reranker_score,
            }
        )
        if text:
            context_parts.append(text)

    answer = generate_answer(args.query, "\n\n".join(context_parts))
    print(json.dumps({"query": args.query, "retrieved_docs": payload, "answer": answer}, indent=2))


if __name__ == "__main__":
    main()
