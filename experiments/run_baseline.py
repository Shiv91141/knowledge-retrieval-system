"""
Run baseline retrieval + generation outside the API server.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from generation.generate_answer import generate_answer
from retrieval.embedder import EmbedderModel
from retrieval.retrieve import retrieve_top_k, set_vector_store
from retrieval.vector_store import VectorStore


def _load_manifest(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline RAG query against a built index.")
    parser.add_argument("--query", required=True, help="User query")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k retrieval")
    parser.add_argument(
        "--manifest",
        default="data/processed/runs/latest_manifest.json",
        help="Path to ingestion manifest",
    )
    parser.add_argument("--embedding-model", help="Embedding model name (defaults to manifest config)")
    args = parser.parse_args()

    manifest = _load_manifest(Path(args.manifest))
    index_path = manifest.get("artifacts", {}).get("index_path")
    if not index_path:
        raise ValueError("Manifest does not contain artifacts.index_path")

    store = VectorStore()
    store.load_index(index_path)
    set_vector_store(store)

    embedding_model = args.embedding_model or manifest.get("config", {}).get("embedding_model", "all-MiniLM-L6-v2")
    embedder = EmbedderModel(model_name=str(embedding_model))
    query_embedding = embedder.embed(args.query)
    results = retrieve_top_k(query_embedding, k=args.top_k)

    context_parts: list[str] = []
    payload = []
    for doc, score in results:
        text = doc.get("text", "") if isinstance(doc, dict) else str(doc)
        source = doc.get("source", "unknown") if isinstance(doc, dict) else "unknown"
        payload.append({"source": source, "score": score, "content": text})
        if text:
            context_parts.append(text)

    answer = generate_answer(args.query, "\n\n".join(context_parts))
    print(json.dumps({"query": args.query, "retrieved_docs": payload, "answer": answer}, indent=2))


if __name__ == "__main__":
    main()
