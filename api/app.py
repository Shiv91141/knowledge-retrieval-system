"""
FastAPI application for the knowledge retrieval system.
"""

from fastapi import FastAPI
from .schemas import QueryRequest, QueryResponse

app = FastAPI(title="Knowledge Retrieval System")


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Process a query and return retrieved documents with answer."""
    pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
