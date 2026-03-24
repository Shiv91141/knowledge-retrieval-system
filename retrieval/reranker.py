"""
Reranker module for ranking retrieved candidates with a cross-encoder model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence


class Reranker:
    """Base reranker interface."""

    def score(self, query: str, candidates: Sequence[str]) -> list[float]:
        raise NotImplementedError

    def rank(self, query: str, candidates: list[str]) -> list[str]:
        scores = self.score(query=query, candidates=candidates)
        ranked_indices = sorted(
            range(len(candidates)),
            key=lambda idx: scores[idx],
            reverse=True,
        )
        return [candidates[idx] for idx in ranked_indices]


@dataclass
class CrossEncoderReranker(Reranker):
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"
    max_length: int = 512
    batch_size: int = 32

    def __post_init__(self) -> None:
        self._model: Any | None = None
        self._load_error: Exception | None = None

    def _load_model(self) -> Any | None:
        if self._model is not None:
            return self._model
        if self._load_error is not None:
            raise RuntimeError(
                f"Reranker model '{self.model_name}' previously failed to load"
            ) from self._load_error
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name,
                max_length=self.max_length,
            )
            return self._model
        except Exception as exc:  # pragma: no cover - import/runtime error path
            self._load_error = exc
            raise RuntimeError(
                f"Failed to load reranker model '{self.model_name}'"
            ) from exc

    def score(self, query: str, candidates: Sequence[str]) -> list[float]:
        if not candidates:
            return []

        model = self._load_model()
        pairs = [[query, text] for text in candidates]
        outputs = model.predict(pairs, batch_size=self.batch_size, convert_to_numpy=True)
        return [float(x) for x in outputs]


def _normalize_scores(scores: Sequence[float]) -> list[float]:
    if not scores:
        return []
    minimum = min(scores)
    maximum = max(scores)
    if maximum - minimum < 1e-9:
        return [0.5 for _ in scores]
    return [(float(score) - minimum) / (maximum - minimum) for score in scores]


def _clean_line(value: Any) -> str:
    text = str(value or "").strip()
    return re.sub(r"\s+", " ", text)


def _build_reranker_text(doc: Any) -> str:
    if not isinstance(doc, dict):
        return str(doc)

    title = _clean_line(doc.get("title"))
    section = _clean_line(doc.get("section_title") or doc.get("section"))
    text = _clean_line(doc.get("text"))

    # Avoid repeating chunk prefixes already present in text.
    normalized_text = text
    if normalized_text.startswith("Document: "):
        normalized_text = re.sub(r"^Document:\s.*?\nSection:\s.*?\n+", "", doc.get("text", ""), flags=re.DOTALL).strip() or text

    parts: list[str] = []
    if title:
        parts.append(f"Document: {title}")
    if section:
        parts.append(f"Section: {section}")
    if normalized_text:
        parts.append(f"Content: {normalized_text}")
    return "\n".join(parts).strip()


def rerank_scored_documents(
    query: str,
    results: Sequence[tuple[Any, float]],
    reranker: Reranker,
    top_k: Optional[int] = None,
    reranker_weight: float = 0.65,
) -> list[tuple[Any, float, float, float]]:
    """
    Rerank retrieval results.

    Returns tuples of (doc, final_score, retrieval_score, reranker_score).
    """
    if not results:
        return []

    docs = [doc for doc, _ in results]
    retrieval_scores = [float(score) for _, score in results]
    texts = [_build_reranker_text(doc) for doc in docs]
    rerank_scores = reranker.score(query=query, candidates=texts)
    normalized_retrieval = _normalize_scores(retrieval_scores)
    normalized_rerank = _normalize_scores(rerank_scores)

    retrieval_weight = max(0.0, 1.0 - float(reranker_weight))
    fused_scores = [
        (float(reranker_weight) * rerank_score) + (retrieval_weight * retrieval_score)
        for rerank_score, retrieval_score in zip(normalized_rerank, normalized_retrieval)
    ]

    ranked_indices = sorted(
        range(len(docs)),
        key=lambda idx: fused_scores[idx],
        reverse=True,
    )
    if top_k is not None and top_k > 0:
        ranked_indices = ranked_indices[:top_k]

    return [
        (
            docs[idx],
            float(fused_scores[idx]),
            float(retrieval_scores[idx]),
            float(rerank_scores[idx]),
        )
        for idx in ranked_indices
    ]
