"""
FastAPI application for the knowledge retrieval system.
"""

import os
import socket
import json
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
try:
    import yaml
except Exception:  # pragma: no cover - optional dependency guard
    yaml = None
from api.document_store import DocumentRegistry, IndexStatusStore, SUPPORTED_EXTENSIONS
from api.github_import import GitHubImportError, import_repository_documents
from .schemas import (
    DeleteDocumentResponse,
    DocumentInfo,
    DocumentListResponse,
    GitHubImportRequest,
    GitHubImportResponse,
    IndexStatusResponse,
    QueryRequest,
    QueryResponse,
    ReindexResponse,
    UploadDocumentResponse,
)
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

@asynccontextmanager
async def lifespan(app: FastAPI):
    _sync_index_status_from_manifest()
    yield


app = FastAPI(title="Knowledge Retrieval System", lifespan=lifespan)

_INDEX_READY = False
_REBUILD_LOCK = threading.Lock()
_APP_CONFIG_PATH = os.getenv("APP_CONFIG_PATH", "configs/app.yaml")
_MODEL_CONFIG_PATH = os.getenv("MODEL_CONFIG_PATH", "configs/model.yaml")
_MANIFEST_PATH = os.getenv("INDEX_MANIFEST_PATH", "data/processed/runs/latest_manifest.json")
_DATA_DIR = os.getenv("DATA_DIR", "data/raw")
_INDEX_OUTPUT_ROOT = os.getenv("INDEX_OUTPUT_ROOT", "data/processed/runs")
_DOCUMENT_REGISTRY_PATH = os.getenv("DOCUMENT_REGISTRY_PATH", "data/processed/app_state/document_registry.json")
_INDEX_STATUS_PATH = os.getenv("INDEX_STATUS_PATH", "data/processed/app_state/index_status.json")
_STATIC_DIR = Path(__file__).parent / "static"
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")




def _find_available_port(host: str, preferred_port: int, attempts: int = 20) -> int:
    for port in range(preferred_port, preferred_port + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No available port found starting from {preferred_port}")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def _normalize_manifest_artifact_path(path: str | Path) -> str:
    return str(Path(str(path).replace("\\", "/")))


def _load_manifest_payload(manifest_path: str | Path) -> dict[str, Any] | None:
    path = Path(manifest_path)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    return payload if isinstance(payload, dict) else None


def _document_to_schema(document: Any) -> DocumentInfo:
    return DocumentInfo(
        id=str(document.id),
        file_name=str(document.file_name),
        extension=str(document.extension),
        relative_path=str(document.relative_path),
        size_bytes=int(document.size_bytes),
        uploaded_at_utc=str(document.uploaded_at_utc),
    )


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
_SERVER_CFG = _APP_CONFIG.get("server", {}) if isinstance(_APP_CONFIG, dict) else {}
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
_DOCUMENT_REGISTRY = DocumentRegistry(_DATA_DIR, _DOCUMENT_REGISTRY_PATH)
_INDEX_STATUS_STORE = IndexStatusStore(_INDEX_STATUS_PATH)


def _build_index(data_dir: str) -> None:
    global _INDEX_READY
    run_dir = build_and_write_latest_manifest(
        data_dir=data_dir,
        output_root=_INDEX_OUTPUT_ROOT,
        app_config=_APP_CONFIG_PATH,
        model_config=_MODEL_CONFIG_PATH,
    )
    manifest_path = Path(_MANIFEST_PATH)
    if not manifest_path.exists():
        raise ValueError(f"Manifest was not generated: {manifest_path} (run: {run_dir})")
    if not _load_prebuilt_index(str(manifest_path)):
        raise ValueError("Failed to load newly built index artifacts.")


def _load_prebuilt_index(manifest_path: str) -> bool:
    global _INDEX_READY
    manifest = _load_manifest_payload(manifest_path)
    if manifest is None:
        return False
    index_path = manifest.get("artifacts", {}).get("index_path")
    if not index_path:
        return False
    index_path = _normalize_manifest_artifact_path(index_path)
    _VECTOR_STORE.load_index(index_path)
    set_vector_store(_VECTOR_STORE)
    _LEXICAL_RETRIEVER.fit(_VECTOR_STORE.documents)
    set_lexical_retriever(_LEXICAL_RETRIEVER)
    _INDEX_READY = True
    _sync_index_status_from_manifest()
    return True


def _sync_index_status_from_manifest(state: str | None = None, last_error: str | None = None) -> dict[str, Any]:
    manifest = _load_manifest_payload(_MANIFEST_PATH)
    current = _INDEX_STATUS_STORE.read()
    payload: dict[str, Any] = {
        "manifest_path": _MANIFEST_PATH,
        "active_run_dir": None,
        "counts": None,
    }
    if manifest is not None:
        index_path = manifest.get("artifacts", {}).get("index_path")
        if index_path:
            payload["active_run_dir"] = str(Path(_normalize_manifest_artifact_path(index_path)).parent)
        payload["counts"] = manifest.get("counts")
    if state is not None:
        payload["state"] = state
    elif current.get("state") != "processing":
        payload["state"] = "ready" if manifest is not None else "idle"
    if last_error is not None:
        payload["last_error"] = last_error
    _INDEX_STATUS_STORE.write(payload)
    return _INDEX_STATUS_STORE.read()


def _run_rebuild_job() -> None:
    global _INDEX_READY
    try:
        _INDEX_READY = False
        _INDEX_STATUS_STORE.write(
            {
                "state": "processing",
                "last_started_at_utc": _utc_now_iso(),
                "last_error": None,
            }
        )
        _build_index(_DATA_DIR)
        _INDEX_STATUS_STORE.write(
            {
                "state": "ready",
                "last_completed_at_utc": _utc_now_iso(),
                "last_error": None,
            }
        )
        _sync_index_status_from_manifest(state="ready")
    except Exception as exc:
        _INDEX_STATUS_STORE.write(
            {
                "state": "failed",
                "last_completed_at_utc": _utc_now_iso(),
                "last_error": str(exc),
            }
        )
        raise
    finally:
        if _REBUILD_LOCK.locked():
            _REBUILD_LOCK.release()


@app.get("/")
def frontend() -> FileResponse:
    index_file = _STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(index_file)


@app.get("/health")
def health_check():
    """Health check endpoint."""
    status = _INDEX_STATUS_STORE.read()
    return {
        "status": "healthy",
        "index_ready": _INDEX_READY,
        "index_state": status.get("state", "idle"),
        "document_count": len(_DOCUMENT_REGISTRY.list_documents()),
    }


@app.get("/documents", response_model=DocumentListResponse)
def list_documents() -> DocumentListResponse:
    documents = [_document_to_schema(doc) for doc in _DOCUMENT_REGISTRY.list_documents()]
    return DocumentListResponse(documents=documents, total_documents=len(documents))


@app.post("/documents/upload", response_model=UploadDocumentResponse)
def upload_document(file: UploadFile = File(...)) -> UploadDocumentResponse:
    extension = Path(file.filename or "").suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Allowed: {allowed}")
    try:
        stored = _DOCUMENT_REGISTRY.save_upload(file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return UploadDocumentResponse(
        document=_document_to_schema(stored),
        message="Document uploaded successfully. Rebuild the index to make it searchable.",
    )


@app.post("/documents/import/github", response_model=GitHubImportResponse)
def import_github_documents(
    request: GitHubImportRequest,
    background_tasks: BackgroundTasks,
) -> GitHubImportResponse:
    try:
        result = import_repository_documents(
            registry=_DOCUMENT_REGISTRY,
            repo_url=request.repo_url,
            branch=request.branch,
            paths=request.paths,
            token=request.token,
        )
    except GitHubImportError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    if _REBUILD_LOCK.acquire(blocking=False):
        _INDEX_STATUS_STORE.write(
            {
                "state": "queued",
                "last_started_at_utc": None,
                "last_completed_at_utc": None,
                "last_error": None,
            }
        )
        background_tasks.add_task(_run_rebuild_job)

    return GitHubImportResponse(
        imported=result["imported"],
        skipped=result["skipped"],
        status="indexing",
        limit_reached=result["limit_reached"],
    )


@app.delete("/documents/{document_id}", response_model=DeleteDocumentResponse)
def delete_document(document_id: str) -> DeleteDocumentResponse:
    removed = _DOCUMENT_REGISTRY.delete_document(document_id)
    if removed is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return DeleteDocumentResponse(
        document=_document_to_schema(removed),
        message="Document deleted successfully. Rebuild the index to remove it from search.",
    )


@app.get("/index/status", response_model=IndexStatusResponse)
def get_index_status() -> IndexStatusResponse:
    status = _sync_index_status_from_manifest()
    return IndexStatusResponse(**status)


@app.post("/index/rebuild", response_model=ReindexResponse)
def rebuild_index(background_tasks: BackgroundTasks) -> ReindexResponse:
    if not _REBUILD_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Index rebuild is already in progress")
    _INDEX_STATUS_STORE.write(
        {
            "state": "queued",
            "last_started_at_utc": None,
            "last_completed_at_utc": None,
            "last_error": None,
        }
    )
    background_tasks.add_task(_run_rebuild_job)
    return ReindexResponse(status="queued", message="Index rebuild started in background")


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Process a query and return retrieved documents with answer."""
    if not _INDEX_READY:
        if not _load_prebuilt_index(_MANIFEST_PATH):
            raise HTTPException(
                status_code=503,
                detail="Index is not built yet. Call POST /index/rebuild and check /index/status before querying.",
            )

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

    host = str(os.getenv("HOST", _SERVER_CFG.get("host", "0.0.0.0")))
    preferred_port = int(os.getenv("PORT", _SERVER_CFG.get("port", 8000)))
    port = _find_available_port(host, preferred_port)
    if port != preferred_port:
        print(f"Port {preferred_port} is busy; starting API on {port} instead.")
    uvicorn.run(app, host=host, port=port)
