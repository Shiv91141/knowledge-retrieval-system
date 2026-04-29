"""
FastAPI application for the knowledge retrieval system.
"""

import os
import json
from pathlib import Path
from typing import Any, List

from fastapi import FastAPI
try:
    import yaml
except Exception:  # pragma: no cover - optional dependency guard
    yaml = None
from .schemas import QueryRequest, QueryResponse
from ingestion.build_index import build_and_write_latest_manifest
from retrieval.embedder import EmbedderModel
from retrieval.lexical_retriever import BM25Retriever
from retrieval.reranker import CrossEncoderReranker, rerank_scored_documents
from retrieval.vector_store import VectorStore
from retrieval.retrieve import (
    retrieve_rerank_candidates,
    retrieve_top_k,
    set_lexical_retriever,
    set_vector_store,
)
from generation.generate_answer import generate_answer

app = FastAPI(title="Knowledge Retrieval System")

_INDEX_READY = False
_APP_CONFIG_PATH = os.getenv("APP_CONFIG_PATH", "configs/app.yaml")
_MODEL_CONFIG_PATH = os.getenv("MODEL_CONFIG_PATH", "configs/model.yaml")
_MANIFEST_PATH = os.getenv("INDEX_MANIFEST_PATH", "data/processed/runs/latest_manifest.json")


def _normalize_manifest_artifact_path(path: str | Path) -> str:
    return str(Path(str(path).replace("\\", "/")))


def _read_yaml(path: str) -> dict[str, Any]:
    if yaml is None:
        return {}
    file_path = Path(path)
    if not file_path.exists():
        return {}
    with file_path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    return payload if isinstance(payload, dict) else {}


_MODEL_CONFIG = _read_yaml(_MODEL_CONFIG_PATH)
_APP_CONFIG = _read_yaml(_APP_CONFIG_PATH)
_EMBED_MODEL = (
    _MODEL_CONFIG.get("embedder", {}).get("model_name")
    if isinstance(_MODEL_CONFIG.get("embedder"), dict)
    else None
) or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
_RETRIEVAL_CFG = _APP_CONFIG.get("retrieval", {}) if isinstance(_APP_CONFIG, dict) else {}
_RETRIEVAL_STRATEGY = str(_RETRIEVAL_CFG.get("strategy", "hybrid"))
_CANDIDATE_MULTIPLIER = int(_RETRIEVAL_CFG.get("candidate_multiplier", 5))
_TERM_BOOST = float(_RETRIEVAL_CFG.get("dense_term_boost", 0.25))
_SOURCE_MAX_CHUNKS = int(_RETRIEVAL_CFG.get("source_max_chunks", 2))
_RRF_K = int(_RETRIEVAL_CFG.get("rrf_k", 60))
_RERANKER_ENABLED = bool(_RETRIEVAL_CFG.get("reranker_enabled", False))
_RERANKER_TOP_K = int(_RETRIEVAL_CFG.get("reranker_top_k", 50))
_RERANKER_DENSE_K = int(_RETRIEVAL_CFG.get("reranker_dense_k", 30))
_RERANKER_SPARSE_K = int(_RETRIEVAL_CFG.get("reranker_sparse_k", 30))
_RERANKER_MODEL = (
    _MODEL_CONFIG.get("reranker", {}).get("model_name")
    if isinstance(_MODEL_CONFIG.get("reranker"), dict)
    else None
) or "cross-encoder/ms-marco-MiniLM-L-12-v2"

_EMBEDDER = EmbedderModel(model_name=_EMBED_MODEL)
_VECTOR_STORE = VectorStore()
_LEXICAL_RETRIEVER = BM25Retriever()
_RERANKER = CrossEncoderReranker(model_name=_RERANKER_MODEL) if _RERANKER_ENABLED else None


def _build_index(data_dir: str) -> None:
    global _INDEX_READY
    # Reuse the offline ingestion/index pipeline to avoid drift with API fallback behavior.
    run_dir = build_and_write_latest_manifest(
        data_dir=data_dir,
        output_root=os.getenv("INDEX_OUTPUT_ROOT", "data/processed/runs"),
        app_config=_APP_CONFIG_PATH,
        model_config=_MODEL_CONFIG_PATH,
    )
    manifest_path = Path(os.getenv("INDEX_MANIFEST_PATH", "data/processed/runs/latest_manifest.json"))
    if not manifest_path.exists():
        raise ValueError(f"Manifest was not generated: {manifest_path} (run: {run_dir})")
    if not _load_prebuilt_index(str(manifest_path)):
        raise ValueError("Failed to load newly built index artifacts.")


def _load_prebuilt_index(manifest_path: str) -> bool:
    global _INDEX_READY
    path = Path(manifest_path)
    if not path.exists():
        return False
    with path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)
    index_path = manifest.get("artifacts", {}).get("index_path")
    if not index_path:
        return False
    index_path = _normalize_manifest_artifact_path(index_path)
    _VECTOR_STORE.load_index(index_path)
    set_vector_store(_VECTOR_STORE)
    _LEXICAL_RETRIEVER.fit(_VECTOR_STORE.documents)
    set_lexical_retriever(_LEXICAL_RETRIEVER)
    _INDEX_READY = True
    return True


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "index_ready": _INDEX_READY}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Process a query and return retrieved documents with answer."""
    data_dir = os.getenv("DATA_DIR", "data/raw")
    if not _INDEX_READY:
        if not _load_prebuilt_index(_MANIFEST_PATH):
            _build_index(data_dir)

    query_embedding = _EMBEDDER.embed(request.query)
    retrieval_k = request.top_k

    results = retrieve_top_k(
        query_embedding,
        query_text=request.query,
        k=retrieval_k,
        strategy=_RETRIEVAL_STRATEGY,
        candidate_multiplier=_CANDIDATE_MULTIPLIER,
        term_boost=_TERM_BOOST,
        source_max_chunks=_SOURCE_MAX_CHUNKS,
        rrf_k=_RRF_K,
    )

    reranked_results = None
    if _RERANKER is not None and request.query.strip():
        rerank_candidates = retrieve_rerank_candidates(
            query_embedding=query_embedding,
            query_text=request.query,
            dense_k=_RERANKER_DENSE_K,
            sparse_k=_RERANKER_SPARSE_K,
            max_candidates=_RERANKER_TOP_K,
            term_boost=_TERM_BOOST,
            rrf_k=_RRF_K,
            vector_store=_VECTOR_STORE,
            lexical_retriever=_LEXICAL_RETRIEVER,
        )
        reranked_results = rerank_scored_documents(
            query=request.query,
            results=rerank_candidates,
            reranker=_RERANKER,
            top_k=request.top_k,
        )
    if reranked_results is not None:
        final_results = [(doc, final_score, retrieval_score, reranker_score) for doc, final_score, retrieval_score, reranker_score in reranked_results]
    else:
        final_results = [(doc, score, None, None) for doc, score in results[: request.top_k]]

    retrieved_docs: List[dict] = []
    context_parts: List[str] = []

    for doc, score, retrieval_score, reranker_score in final_results:
        text = doc.get("text", "") if isinstance(doc, dict) else str(doc)
        source = doc.get("source", "unknown") if isinstance(doc, dict) else "unknown"
        chunk_id = doc.get("chunk_id") if isinstance(doc, dict) else None
        global_chunk_id = doc.get("global_chunk_id") if isinstance(doc, dict) else None
        chunk_uid = doc.get("chunk_uid") if isinstance(doc, dict) else None
        retrieved_docs.append(
            {
                "content": text,
                "score": score,
                "source": source,
                "chunk_id": chunk_id,
                "global_chunk_id": global_chunk_id,
                "chunk_uid": chunk_uid,
                "retrieval_score": retrieval_score,
                "reranker_score": reranker_score,
            }
        )
        if text:
            context_parts.append(text)

    context = "\n\n".join(context_parts)
    answer = generate_answer(request.query, context)
    return QueryResponse(query=request.query, retrieved_docs=retrieved_docs, answer=answer)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
