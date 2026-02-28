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
from ingestion.load_documents import load_all_from_directory
from ingestion.chunk_documents import chunk_documents
from ingestion.clean_text import clean_text
from retrieval.embedder import EmbedderModel
from retrieval.vector_store import VectorStore
from retrieval.retrieve import retrieve_top_k, set_vector_store
from generation.generate_answer import generate_answer

app = FastAPI(title="Knowledge Retrieval System")

_INDEX_READY = False
_APP_CONFIG_PATH = os.getenv("APP_CONFIG_PATH", "configs/app.yaml")
_MODEL_CONFIG_PATH = os.getenv("MODEL_CONFIG_PATH", "configs/model.yaml")
_MANIFEST_PATH = os.getenv("INDEX_MANIFEST_PATH", "data/processed/runs/latest_manifest.json")


def _read_yaml(path: str) -> dict[str, Any]:
    if yaml is None:
        return {}
    file_path = Path(path)
    if not file_path.exists():
        return {}
    with file_path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    return payload if isinstance(payload, dict) else {}


_APP_CONFIG = _read_yaml(_APP_CONFIG_PATH)
_MODEL_CONFIG = _read_yaml(_MODEL_CONFIG_PATH)
_EMBED_MODEL = (
    _MODEL_CONFIG.get("embedder", {}).get("model_name")
    if isinstance(_MODEL_CONFIG.get("embedder"), dict)
    else None
) or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
_CHUNK_SIZE = int((_APP_CONFIG.get("retrieval", {}) or {}).get("chunk_size", 512))
_CHUNK_OVERLAP = int((_APP_CONFIG.get("retrieval", {}) or {}).get("chunk_overlap", 50))

_EMBEDDER = EmbedderModel(model_name=_EMBED_MODEL)
_VECTOR_STORE = VectorStore()


def _build_index(data_dir: str) -> None:
    global _INDEX_READY
    documents = load_all_from_directory(data_dir)
    for doc in documents:
        doc["text"] = clean_text(doc.get("text", ""))
    chunks = chunk_documents(documents, chunk_size=_CHUNK_SIZE, overlap=_CHUNK_OVERLAP, clean=False)
    texts = [chunk["text"] for chunk in chunks]
    if not texts:
        raise ValueError("No documents found to index.")

    embeddings = _EMBEDDER.embed_batch(texts)
    _VECTOR_STORE.build_index(embeddings, documents=chunks)
    set_vector_store(_VECTOR_STORE)
    _INDEX_READY = True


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
    _VECTOR_STORE.load_index(index_path)
    set_vector_store(_VECTOR_STORE)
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
    results = retrieve_top_k(query_embedding, k=request.top_k)
    retrieved_docs: List[dict] = []
    context_parts: List[str] = []

    for doc, score in results:
        text = doc.get("text", "") if isinstance(doc, dict) else str(doc)
        source = doc.get("source", "unknown") if isinstance(doc, dict) else "unknown"
        retrieved_docs.append({"content": text, "score": score, "source": source})
        if text:
            context_parts.append(text)

    context = "\n\n".join(context_parts)
    answer = generate_answer(request.query, context)
    return QueryResponse(query=request.query, retrieved_docs=retrieved_docs, answer=answer)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
