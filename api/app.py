"""
FastAPI application for the knowledge retrieval system.
"""

import asyncio
import json
import os
import shutil
import socket
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

try:
    import yaml
except Exception:  # pragma: no cover - optional dependency guard
    yaml = None
from api.document_store import SUPPORTED_EXTENSIONS
from api.github_import import GitHubImportError, import_repository_documents
from api.workspaces import WorkspaceError, WorkspaceManager, WorkspaceState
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
from retrieval.reranker import CrossEncoderReranker, rerank_scored_documents
from retrieval.retrieve import (
    retrieve_rerank_candidates,
    retrieve_top_k,
)
from generation.generate_answer import generate_answer

_APP_CONFIG_PATH = os.getenv("APP_CONFIG_PATH", "configs/app.yaml")
_MODEL_CONFIG_PATH = os.getenv("MODEL_CONFIG_PATH", "configs/model.yaml")
_WORKSPACE_ROOT = os.getenv("WORKSPACE_ROOT", "data/workspaces")
_STATIC_DIR = Path(__file__).parent / "static"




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
_RERANKER = CrossEncoderReranker(model_name=_RERANKER_MODEL) if _RERANKER_ENABLED else None
_WORKSPACES = WorkspaceManager(_WORKSPACE_ROOT)


async def _workspace_cleanup_loop() -> None:
    while True:
        await asyncio.sleep(_WORKSPACES.cleanup_interval_seconds)
        _WORKSPACES.cleanup_expired()


@asynccontextmanager
async def lifespan(app: FastAPI):
    _WORKSPACES.purge_startup_workspaces()
    cleanup_task = asyncio.create_task(_workspace_cleanup_loop())
    try:
        yield
    finally:
        cleanup_task.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup_task


app = FastAPI(title="Knowledge Retrieval System", lifespan=lifespan)
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


def _raise_workspace_error(error: WorkspaceError) -> None:
    raise HTTPException(status_code=error.status_code, detail=error.detail) from error


def _get_workspace(request: Request, response: Response) -> WorkspaceState:
    try:
        return _WORKSPACES.resolve(request, response)
    except WorkspaceError as error:
        _raise_workspace_error(error)


def _load_workspace_index(workspace: WorkspaceState) -> bool:
    manifest = _load_manifest_payload(workspace.manifest_path)
    if manifest is None:
        return False
    index_path = manifest.get("artifacts", {}).get("index_path")
    if not index_path:
        return False
    from retrieval.vector_store import VectorStore

    vector_store = VectorStore()
    vector_store.load_index(_normalize_manifest_artifact_path(index_path))
    lexical_retriever = workspace.lexical_retriever.__class__()
    lexical_retriever.fit(vector_store.documents)
    workspace.vector_store = vector_store
    workspace.lexical_retriever = lexical_retriever
    workspace.index_ready = True
    _sync_workspace_status(workspace)
    return True


def _build_workspace_index(workspace: WorkspaceState) -> None:
    previous_manifest = workspace.manifest_path.read_bytes() if workspace.manifest_path.exists() else None
    run_dir = build_and_write_latest_manifest(
        data_dir=str(workspace.root_dir),
        output_root=str(workspace.runs_dir),
        app_config=_APP_CONFIG_PATH,
        model_config=_MODEL_CONFIG_PATH,
        embedder=_EMBEDDER,
    )
    run_bytes = sum(path.stat().st_size for path in run_dir.rglob("*") if path.is_file())
    manifest_bytes = workspace.manifest_path.stat().st_size if workspace.manifest_path.exists() else 0
    if run_bytes + manifest_bytes > _WORKSPACES.max_index_bytes:
        try:
            shutil.rmtree(run_dir)
        finally:
            if previous_manifest is None:
                workspace.manifest_path.unlink(missing_ok=True)
            else:
                workspace.manifest_path.write_bytes(previous_manifest)
        raise ValueError(
            f"Workspace index exceeds the configured limit of {_WORKSPACES.max_index_bytes} bytes."
        )
    if not workspace.manifest_path.exists():
        raise ValueError(f"Manifest was not generated: {workspace.manifest_path} (run: {run_dir})")
    if not _load_workspace_index(workspace):
        raise ValueError("Failed to load newly built index artifacts.")
    for previous_run in workspace.runs_dir.iterdir():
        if previous_run.is_dir() and previous_run.resolve() != run_dir.resolve():
            shutil.rmtree(previous_run)


def _sync_workspace_status(
    workspace: WorkspaceState,
    state: str | None = None,
    last_error: str | None = None,
) -> dict[str, Any]:
    manifest = _load_manifest_payload(workspace.manifest_path)
    current = workspace.index_status.read()
    payload: dict[str, Any] = {
        "manifest_path": str(workspace.manifest_path),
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
    elif current.get("state") not in {"queued", "processing"}:
        payload["state"] = "ready" if manifest is not None else "idle"
    if last_error is not None:
        payload["last_error"] = last_error
    workspace.index_status.write(payload)
    return workspace.index_status.read()


def _run_rebuild_job(workspace: WorkspaceState) -> None:
    with workspace.data_lock:
        try:
            workspace.index_ready = False
            workspace.index_status.write(
                {
                    "state": "processing",
                    "last_started_at_utc": _utc_now_iso(),
                    "last_error": None,
                }
            )
            _build_workspace_index(workspace)
            workspace.index_status.write(
                {
                    "state": "ready",
                    "last_completed_at_utc": _utc_now_iso(),
                    "last_error": None,
                }
            )
            _sync_workspace_status(workspace, state="ready")
        except Exception as exc:
            workspace.index_status.write(
                {
                    "state": "failed",
                    "last_completed_at_utc": _utc_now_iso(),
                    "last_error": str(exc),
                }
            )
        finally:
            _WORKSPACES.release_rebuild(workspace)


def _queue_rebuild(workspace: WorkspaceState, background_tasks: BackgroundTasks) -> bool:
    try:
        _WORKSPACES.acquire_rebuild(workspace)
    except WorkspaceError as error:
        if error.status_code == 409:
            return False
        _raise_workspace_error(error)
    try:
        workspace.index_status.write(
            {"state": "queued", "last_started_at_utc": None, "last_completed_at_utc": None, "last_error": None}
        )
        background_tasks.add_task(_run_rebuild_job, workspace)
    except Exception:
        _WORKSPACES.release_rebuild(workspace)
        raise
    return True


def _upload_size(upload: UploadFile) -> int:
    upload.file.seek(0, os.SEEK_END)
    size = upload.file.tell()
    upload.file.seek(0)
    return int(size)


@app.get("/")
def frontend() -> FileResponse:
    index_file = _STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(index_file)


@app.get("/health/live")
def liveness_check() -> dict[str, str]:
    """Process liveness check that does not create an anonymous workspace."""
    return {"status": "healthy"}


@app.get("/health")
def health_check(workspace: WorkspaceState = Depends(_get_workspace)) -> dict[str, Any]:
    """Workspace-scoped health check."""
    return {"status": "healthy", "index_ready": workspace.index_ready}


@app.get("/documents", response_model=DocumentListResponse)
def list_documents(workspace: WorkspaceState = Depends(_get_workspace)) -> DocumentListResponse:
    with workspace.data_lock:
        documents = [_document_to_schema(doc) for doc in workspace.registry.list_documents()]
    return DocumentListResponse(documents=documents, total_documents=len(documents))


@app.post("/documents/upload", response_model=UploadDocumentResponse)
def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    workspace: WorkspaceState = Depends(_get_workspace),
) -> UploadDocumentResponse:
    extension = Path(file.filename or "").suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Allowed: {allowed}")
    try:
        _WORKSPACES.check_rate_limit(workspace, "upload")
        with workspace.data_lock:
            _WORKSPACES.ensure_document_capacity(workspace, _upload_size(file))
            stored = workspace.registry.save_upload(file)
    except WorkspaceError as exc:
        _raise_workspace_error(exc)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    started = _queue_rebuild(workspace, background_tasks)
    message = (
        "Document uploaded successfully. Index rebuild started in background."
        if started
        else "Document uploaded. A rebuild is already in progress."
    )
    return UploadDocumentResponse(
        document=_document_to_schema(stored),
        message=message,
    )


@app.post("/documents/import/github", response_model=GitHubImportResponse)
def import_github_documents(
    request: GitHubImportRequest,
    background_tasks: BackgroundTasks,
    workspace: WorkspaceState = Depends(_get_workspace),
) -> GitHubImportResponse:
    try:
        _WORKSPACES.check_rate_limit(workspace, "import")
        with workspace.data_lock:
            remaining_documents, remaining_bytes = _WORKSPACES.ensure_document_capacity(workspace)
            result = import_repository_documents(
                registry=workspace.registry,
                repo_url=request.repo_url,
                branch=request.branch,
                paths=request.paths,
                token=request.token,
                max_files=remaining_documents,
                max_total_bytes=remaining_bytes,
            )
    except WorkspaceError as exc:
        _raise_workspace_error(exc)
    except GitHubImportError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    _queue_rebuild(workspace, background_tasks)

    return GitHubImportResponse(
        imported=result["imported"],
        skipped=result["skipped"],
        status="indexing",
        limit_reached=result["limit_reached"],
        message="Repeated imports add files again; duplicates are allowed.",
    )


@app.delete("/documents/{document_id}", response_model=DeleteDocumentResponse)
def delete_document(
    document_id: str,
    background_tasks: BackgroundTasks,
    workspace: WorkspaceState = Depends(_get_workspace),
) -> DeleteDocumentResponse:
    with workspace.data_lock:
        removed = workspace.registry.delete_document(document_id)
    if removed is None:
        raise HTTPException(status_code=404, detail="Document not found")
    started = _queue_rebuild(workspace, background_tasks)
    message = (
        "Document deleted successfully. Index rebuild started in background."
        if started
        else "Document deleted. A rebuild is already in progress."
    )
    return DeleteDocumentResponse(
        document=_document_to_schema(removed),
        message=message,
    )


@app.get("/index/status", response_model=IndexStatusResponse)
def get_index_status(workspace: WorkspaceState = Depends(_get_workspace)) -> IndexStatusResponse:
    return IndexStatusResponse(**_sync_workspace_status(workspace))


@app.post("/index/rebuild", response_model=ReindexResponse)
def rebuild_index(
    background_tasks: BackgroundTasks,
    workspace: WorkspaceState = Depends(_get_workspace),
) -> ReindexResponse:
    try:
        _WORKSPACES.check_rate_limit(workspace, "rebuild")
    except WorkspaceError as exc:
        _raise_workspace_error(exc)
    if not _queue_rebuild(workspace, background_tasks):
        raise HTTPException(status_code=409, detail="Index rebuild is already in progress for this workspace")
    return ReindexResponse(status="queued", message="Index rebuild started in background")


@app.post("/query", response_model=QueryResponse)
def query(
    request: QueryRequest,
    workspace: WorkspaceState = Depends(_get_workspace),
):
    """Process a query and return retrieved documents with answer."""
    try:
        _WORKSPACES.check_rate_limit(workspace, "query")
    except WorkspaceError as exc:
        _raise_workspace_error(exc)

    with workspace.data_lock:
        if not workspace.index_ready:
            status = workspace.index_status.read().get("state")
            if status in {"queued", "processing"}:
                raise HTTPException(status_code=503, detail="Index is building. Check /index/status and try again when ready.")
            if not _load_workspace_index(workspace):
                raise HTTPException(
                    status_code=503,
                    detail="Index is not built yet. Upload documents or call POST /index/rebuild first.",
                )

        query_embedding = _EMBEDDER.embed(request.query)
        results = retrieve_top_k(
            query_embedding,
            query_text=request.query,
            k=request.top_k,
            strategy=_RETRIEVAL_STRATEGY,
            candidate_multiplier=_CANDIDATE_MULTIPLIER,
            term_boost=_TERM_BOOST,
            source_max_chunks=_SOURCE_MAX_CHUNKS,
            rrf_k=_RRF_K,
            vector_store=workspace.vector_store,
            lexical_retriever=workspace.lexical_retriever,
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
                vector_store=workspace.vector_store,
                lexical_retriever=workspace.lexical_retriever,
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
