"""
Request and response models for FastAPI.
"""

from pydantic import BaseModel
from typing import Optional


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
