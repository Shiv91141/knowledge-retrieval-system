"""
Reranker module for ranking retrieved candidates using pretrained or fine-tuned models.
"""

class Reranker:
    """Base reranker interface."""
    
    def rank(self, query: str, candidates: list[str]) -> list[str]:
        """Rerank candidates based on relevance to query."""
        pass
