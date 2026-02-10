"""
Request and response models for FastAPI.
"""

from pydantic import BaseModel


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


class RetrievedDocument(BaseModel):
    content: str
    score: float
    source: str


class QueryResponse(BaseModel):
    query: str
    retrieved_docs: list[RetrievedDocument]
    answer: str
