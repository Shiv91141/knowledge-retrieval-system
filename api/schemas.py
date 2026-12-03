"""
Request and response models for FastAPI.
"""

from typing import Optional

from pydantic import BaseModel


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


class RetrievedDocument(BaseModel):
    content: str
    score: float
    source: str
    chunk_id: Optional[int] = None
    global_chunk_id: Optional[int] = None
    chunk_uid: Optional[str] = None
    retrieval_score: Optional[float] = None
    reranker_score: Optional[float] = None


class QueryResponse(BaseModel):
    query: str
    retrieved_docs: list[RetrievedDocument]
    answer: str


class DocumentInfo(BaseModel):
    id: str
    file_name: str
    extension: str
    relative_path: str
    size_bytes: int
    uploaded_at_utc: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    total_documents: int


class UploadDocumentResponse(BaseModel):
    document: DocumentInfo
    message: str


class GitHubImportRequest(BaseModel):
    repo_url: str
    branch: Optional[str] = None
    paths: Optional[list[str]] = None
    token: Optional[str] = None


class GitHubImportResponse(BaseModel):
    imported: int
    skipped: dict[str, int]
    status: str
    limit_reached: bool = False
    message: str


class DeleteDocumentResponse(BaseModel):
    document: DocumentInfo
    message: str


class ReindexResponse(BaseModel):
    status: str
    message: str


class IndexStatusResponse(BaseModel):
    state: str
    last_started_at_utc: Optional[str] = None
    last_completed_at_utc: Optional[str] = None
    last_error: Optional[str] = None
    active_run_dir: Optional[str] = None
    manifest_path: Optional[str] = None
    counts: Optional[dict] = None
