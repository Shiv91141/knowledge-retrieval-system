"""
Embedding model wrapper for text-to-vector conversion.
"""
from __future__ import annotations

import hashlib
import math
from typing import List, Optional

class EmbedderModel:
    """Wrapper for embedding models."""
    
    def __init__(self, model_name: str, dimension: int = 384):
        self.model_name = model_name
        self.dimension = dimension
        self._backend = "hash"
        self._model = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError:
            return

        self._model = SentenceTransformer(self.model_name)
        self._backend = "sentence-transformers"
    
    def embed(self, text: str) -> list[float]:
        """Generate embedding for text."""
        if self._backend == "sentence-transformers" and self._model is not None:
            embedding = self._model.encode(text, normalize_embeddings=True)
            return [float(x) for x in embedding]
        return self._hash_embedding(text)
    
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        if self._backend == "sentence-transformers" and self._model is not None:
            embeddings = self._model.encode(texts, normalize_embeddings=True)
            return [[float(x) for x in row] for row in embeddings]
        return [self._hash_embedding(text) for text in texts]

    def _hash_embedding(self, text: str) -> List[float]:
        vector = [0.0] * self.dimension
        for token in text.split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            vector[idx] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]
