"""
Embedding model wrapper for text-to-vector conversion.
"""

class EmbedderModel:
    """Wrapper for embedding models."""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
    
    def embed(self, text: str) -> list[float]:
        """Generate embedding for text."""
        pass
    
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        pass
