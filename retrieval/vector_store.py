"""
FAISS vector store for efficient similarity search.
"""
from __future__ import annotations

import json
import math
from typing import Any, List, Optional, Tuple

try:  # optional dependency
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover - import guard
    np = None

try:  # optional dependency
    import faiss  # type: ignore
except Exception:  # pragma: no cover - import guard
    faiss = None

class VectorStore:
    """FAISS-based vector store for document retrieval."""

    def __init__(self) -> None:
        self.index = None
        self.documents: List[Any] = []
        self._vectors: List[List[float]] = []
    
    def build_index(self, embeddings: list[list[float]], documents: Optional[list[Any]] = None):
        """Build FAISS index from embeddings."""
        if not embeddings:
            raise ValueError("embeddings cannot be empty")
        self.documents = documents or []

        if faiss is not None and np is not None:
            vectors = np.array(embeddings, dtype="float32")
            vectors = self._normalize_np(vectors)
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            self.index = index
            self._vectors = []
        else:
            self._vectors = self._normalize_py(embeddings)
            self.index = None
    
    def save_index(self, path: str):
        """Save index to disk."""
        if faiss is not None and self.index is not None:
            faiss.write_index(self.index, path)
            meta = {"documents": self.documents}
            with open(f"{path}.meta.json", "w", encoding="utf-8") as file:
                json.dump(meta, file)
            return

        payload = {"vectors": self._vectors, "documents": self.documents}
        with open(path, "w", encoding="utf-8") as file:
            json.dump(payload, file)
    
    def load_index(self, path: str):
        """Load index from disk."""
        if faiss is not None:
            try:
                self.index = faiss.read_index(path)
                meta_path = f"{path}.meta.json"
                with open(meta_path, "r", encoding="utf-8") as file:
                    meta = json.load(file)
                self.documents = meta.get("documents", [])
                self._vectors = []
                return
            except Exception:
                pass

        with open(path, "r", encoding="utf-8") as file:
            payload = json.load(file)
        self._vectors = payload.get("vectors", [])
        self.documents = payload.get("documents", [])
        self.index = None

    def search(self, query_embedding: list[float], k: int = 5) -> List[Tuple[Any, float]]:
        """Search for top-k most similar documents."""
        if k <= 0:
            return []

        if faiss is not None and self.index is not None and np is not None:
            vector = np.array([query_embedding], dtype="float32")
            vector = self._normalize_np(vector)
            scores, indices = self.index.search(vector, k)
            results: List[Tuple[Any, float]] = []
            for idx, score in zip(indices[0], scores[0]):
                if idx < 0:
                    continue
                doc = self.documents[idx] if idx < len(self.documents) else idx
                results.append((doc, float(score)))
            return results

        normalized_query = self._normalize_py([query_embedding])[0]
        scored: List[Tuple[int, float]] = []
        for idx, vector in enumerate(self._vectors):
            score = self._dot(normalized_query, vector)
            scored.append((idx, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        results = []
        for idx, score in scored[:k]:
            doc = self.documents[idx] if idx < len(self.documents) else idx
            results.append((doc, float(score)))
        return results

    def _normalize_np(self, vectors):  # type: ignore[no-untyped-def]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return vectors / norms

    def _normalize_py(self, vectors: list[list[float]]) -> list[list[float]]:
        normalized = []
        for vector in vectors:
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            normalized.append([value / norm for value in vector])
        return normalized

    def _dot(self, a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))
