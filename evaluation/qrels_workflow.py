from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evaluation.generate_runs import _apply_source_cap, _load_manifest, _read_yaml, _results_to_ranked_docs
from evaluation.trec_io import load_qrels, load_queries, write_qrels
from retrieval.embedder import EmbedderModel
from retrieval.lexical_retriever import BM25Retriever
from retrieval.reranker import CrossEncoderReranker, rerank_scored_documents
from retrieval.retrieve import retrieve_top_k, set_lexical_retriever, set_vector_store
from retrieval.vector_store import VectorStore


def _normalize_manifest_artifact_path(path: str | Path) -> str:
    return str(Path(str(path).replace("\\", "/")))


def load_chunks_by_id(chunks_path: str | Path) -> dict[str, dict[str, Any]]:
    file_path = Path(_normalize_manifest_artifact_path(chunks_path))
    chunks: dict[str, dict[str, Any]] = {}
    with file_path.open("r", encoding="utf-8") as file:
        for line_no, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"Invalid chunk row at line {line_no} in {file_path}")
            chunk_id = payload.get("global_chunk_id")
            if chunk_id is None:
                continue
            chunks[str(chunk_id)] = payload
    if not chunks:
        raise ValueError(f"No chunks with global_chunk_id found in {file_path}")
    return chunks


def build_retrieval_context(
    manifest_path: str | Path,
    app_config_path: str | Path,
    model_config_path: str | Path,
    embedding_model_override: str | None = None,
    reranker_model_override: str | None = None,
) -> dict[str, Any]:
    manifest = _load_manifest(manifest_path)
    app_config = _read_yaml(app_config_path)
    model_config = _read_yaml(model_config_path)

    retrieval_cfg = app_config.get("retrieval", {}) if isinstance(app_config.get("retrieval"), dict) else {}
    candidate_multiplier = int(retrieval_cfg.get("candidate_multiplier", 5))
    term_boost = float(retrieval_cfg.get("dense_term_boost", 0.25))
    source_max_chunks = int(retrieval_cfg.get("source_max_chunks", 2))
    rrf_k = int(retrieval_cfg.get("rrf_k", 60))

    index_path = manifest.get("artifacts", {}).get("index_path")
    chunks_path = manifest.get("artifacts", {}).get("chunks_path")
    if not index_path or not chunks_path:
        raise ValueError("Manifest must contain artifacts.index_path and artifacts.chunks_path")
    index_path = _normalize_manifest_artifact_path(index_path)
    chunks_path = _normalize_manifest_artifact_path(chunks_path)

    store = VectorStore()
    store.load_index(index_path)
    set_vector_store(store)

    lexical = BM25Retriever()
    lexical.fit(store.documents)
    set_lexical_retriever(lexical)

    embedding_model = embedding_model_override or manifest.get("config", {}).get("embedding_model")
    if not embedding_model:
        embedding_model = model_config.get("embedder", {}).get("model_name", "sentence-transformers/all-MiniLM-L6-v2")
    embedder = EmbedderModel(model_name=str(embedding_model))

    reranker_model = reranker_model_override or model_config.get("reranker", {}).get("model_name", "cross-encoder/ms-marco-MiniLM-L-12-v2")
    reranker = CrossEncoderReranker(model_name=str(reranker_model))

    chunks_by_id = load_chunks_by_id(chunks_path)

    return {
        "manifest": manifest,
        "store": store,
        "lexical": lexical,
        "embedder": embedder,
        "reranker": reranker,
        "chunks_by_id": chunks_by_id,
        "candidate_multiplier": candidate_multiplier,
        "term_boost": term_boost,
        "source_max_chunks": source_max_chunks,
        "rrf_k": rrf_k,
    }


def pool_query_candidates(
    query: str,
    top_k: int,
    context: dict[str, Any],
    include_runs: list[str],
    rerank_candidate_k: int,
    rerank_base_strategy: str,
) -> dict[str, list[tuple[str, float]]]:
    embedder: EmbedderModel = context["embedder"]
    store: VectorStore = context["store"]
    lexical: BM25Retriever = context["lexical"]
    reranker: CrossEncoderReranker = context["reranker"]
    candidate_multiplier = int(context["candidate_multiplier"])
    term_boost = float(context["term_boost"])
    source_max_chunks = int(context["source_max_chunks"])
    rrf_k = int(context["rrf_k"])

    query_embedding = embedder.embed(query)
    pooled: dict[str, list[tuple[str, float]]] = {}

    if "dense" in include_runs:
        dense = retrieve_top_k(
            query_embedding=query_embedding,
            query_text=query,
            k=top_k,
            strategy="dense",
            candidate_multiplier=candidate_multiplier,
            term_boost=term_boost,
            source_max_chunks=source_max_chunks,
            rrf_k=rrf_k,
            vector_store=store,
            lexical_retriever=lexical,
        )
        pooled["dense"] = _results_to_ranked_docs(dense, k=top_k)

    if "sparse" in include_runs:
        sparse = lexical.search(query, k=max(top_k, top_k * max(candidate_multiplier, 1)))
        sparse = _apply_source_cap(sparse, k=top_k, source_max_chunks=source_max_chunks)
        pooled["sparse"] = _results_to_ranked_docs(sparse, k=top_k)

    if "hybrid" in include_runs:
        hybrid = retrieve_top_k(
            query_embedding=query_embedding,
            query_text=query,
            k=top_k,
            strategy="hybrid",
            candidate_multiplier=candidate_multiplier,
            term_boost=term_boost,
            source_max_chunks=source_max_chunks,
            rrf_k=rrf_k,
            vector_store=store,
            lexical_retriever=lexical,
        )
        pooled["hybrid"] = _results_to_ranked_docs(hybrid, k=top_k)

    if "rerank" in include_runs:
        candidates = retrieve_top_k(
            query_embedding=query_embedding,
            query_text=query,
            k=rerank_candidate_k,
            strategy=rerank_base_strategy,
            candidate_multiplier=candidate_multiplier,
            term_boost=term_boost,
            source_max_chunks=source_max_chunks,
            rrf_k=rrf_k,
            vector_store=store,
            lexical_retriever=lexical,
        )
        reranked = rerank_scored_documents(
            query=query,
            results=candidates,
            reranker=reranker,
            top_k=top_k,
        )
        pooled["rerank"] = _results_to_ranked_docs(
            [(doc, final_score) for doc, final_score, _, _ in reranked],
            k=top_k,
        )

    return pooled


def existing_judgments_from_qrels(qrels_path: str | Path) -> dict[tuple[str, str], int]:
    if not Path(qrels_path).exists():
        return {}
    qrels = load_qrels(qrels_path)
    judgments: dict[tuple[str, str], int] = {}
    for qid, doc_map in qrels.items():
        for doc_id, rel in doc_map.items():
            judgments[(str(qid), str(doc_id))] = int(rel)
    return judgments


def write_label_dataset(path: str | Path, rows: list[dict[str, Any]]) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(rows, file, ensure_ascii=True, indent=2)


def labels_to_qrels(
    labels_path: str | Path,
    output_path: str | Path,
    min_relevance: int = 0,
) -> int:
    file_path = Path(labels_path)
    with file_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list):
        raise ValueError(f"{file_path} must contain a JSON array")

    qrels: dict[str, dict[str, int]] = {}
    written = 0
    for row in payload:
        if not isinstance(row, dict):
            continue
        relevance = row.get("relevance")
        if relevance is None:
            continue
        relevance_int = int(relevance)
        if relevance_int < min_relevance:
            continue
        qid = str(row["query_id"])
        chunk_id = str(row["chunk_id"])
        qrels.setdefault(qid, {})[chunk_id] = relevance_int
        written += 1

    if not qrels:
        raise ValueError("No labeled rows found for qrels export")
    write_qrels(output_path, qrels)
    return written
