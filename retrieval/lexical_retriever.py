"""
Lightweight BM25 lexical retriever for hybrid search.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, List, Tuple


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", (text or "").lower())


class BM25Retriever:
    """In-memory BM25 retriever over chunk documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents: list[Any] = []
        self._doc_lens: list[int] = []
        self._avg_doc_len: float = 0.0
        self._doc_tf: list[Counter[str]] = []
        self._df: dict[str, int] = defaultdict(int)
        self._fitted = False

    def fit(self, documents: list[Any]) -> None:
        self.documents = documents
        self._doc_lens = []
        self._doc_tf = []
        self._df = defaultdict(int)

        for doc in documents:
            text = doc.get("text", "") if isinstance(doc, dict) else str(doc)
            tokens = _tokenize(text)
            tf = Counter(tokens)
            self._doc_tf.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf.keys():
                self._df[term] += 1

        self._avg_doc_len = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 0.0
        self._fitted = True

    def search(self, query: str, k: int = 10) -> List[Tuple[Any, float]]:
        if not self._fitted or not self.documents or k <= 0:
            return []
        query_terms = _tokenize(query)
        if not query_terms:
            return []

        n_docs = len(self.documents)
        scores: list[Tuple[int, float]] = []
        for i, tf in enumerate(self._doc_tf):
            doc_len = self._doc_lens[i] or 1
            norm = 1.0 - self.b + self.b * (doc_len / (self._avg_doc_len or 1.0))
            score = 0.0
            for term in query_terms:
                term_df = self._df.get(term, 0)
                if term_df == 0:
                    continue
                idf = math.log(1.0 + (n_docs - term_df + 0.5) / (term_df + 0.5))
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                denom = freq + self.k1 * norm
                score += idf * ((freq * (self.k1 + 1.0)) / denom)
            scores.append((i, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        results: list[Tuple[Any, float]] = []
        for idx, score in scores[:k]:
            results.append((self.documents[idx], float(score)))
        return results
