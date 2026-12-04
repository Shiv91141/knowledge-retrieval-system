"""
Offline ingestion pipeline for baseline RAG.

Builds cleaned chunks, embeddings, vector index, and a run manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

try:
    import yaml
except Exception:  # pragma: no cover - optional dependency guard
    yaml = None

from ingestion.chunk_documents import chunk_documents
from ingestion.clean_text import clean_text
from ingestion.load_documents import load_all_from_directory_with_report
from retrieval.embedder import EmbedderModel
from retrieval.vector_store import VectorStore


def _read_yaml(path: Path) -> dict[str, Any]:
    if yaml is None:
        return {}
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file) or {}
    return loaded if isinstance(loaded, dict) else {}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _config_hash(config: dict[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:8]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=True, indent=2)


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=True))
            file.write("\n")


def build_artifacts(
    data_dir: Path,
    output_root: Path,
    app_config_path: Path,
    model_config_path: Path,
    embedder: EmbedderModel | None = None,
) -> Path:
    app_config = _read_yaml(app_config_path)
    model_config = _read_yaml(model_config_path)

    retrieval_cfg = app_config.get("retrieval", {}) if isinstance(app_config, dict) else {}
    # `chunk_size` is only for legacy window chunking. For structure chunking,
    # use min/max bounds from config.
    chunk_size = int(retrieval_cfg.get("chunk_size", retrieval_cfg.get("chunk_max_tokens", 350)))
    overlap = int(retrieval_cfg.get("chunk_overlap", 50))
    chunking_strategy = str(retrieval_cfg.get("chunking_strategy", "structure"))
    chunk_min_tokens = int(retrieval_cfg.get("chunk_min_tokens", 200))
    chunk_max_tokens = int(retrieval_cfg.get("chunk_max_tokens", 350))

    embedder_cfg = model_config.get("embedder", {}) if isinstance(model_config, dict) else {}
    model_name = str(embedder_cfg.get("model_name", "all-MiniLM-L6-v2"))

    build_config: dict[str, Any] = {
        "data_dir": str(data_dir),
        "chunking_strategy": chunking_strategy,
        "embedding_model": model_name,
    }
    if chunking_strategy == "window":
        build_config["chunk_size"] = chunk_size
        build_config["chunk_overlap"] = overlap
    else:
        build_config["chunk_min_tokens"] = chunk_min_tokens
        build_config["chunk_max_tokens"] = chunk_max_tokens
        build_config["chunk_overlap"] = overlap
    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_root / f"{run_id}_{_config_hash(build_config)}"
    run_dir.mkdir(parents=True, exist_ok=True)

    documents, failures = load_all_from_directory_with_report(str(data_dir))
    cleaned_documents: list[dict[str, Any]] = []
    for doc in documents:
        cleaned = dict(doc)
        cleaned["text"] = clean_text(doc.get("text", ""))
        cleaned["doc_hash"] = _sha256_text(cleaned["text"])
        cleaned_documents.append(cleaned)

    chunks = chunk_documents(
        cleaned_documents,
        chunk_size=chunk_size,
        overlap=overlap,
        min_tokens=chunk_min_tokens,
        max_tokens=chunk_max_tokens,
        clean=False,
        strategy=chunking_strategy,
    )
    texts = [chunk["text"] for chunk in chunks]
    if not texts:
        raise ValueError("No chunks produced from ingestion input.")

    if embedder is None:
        embedder = EmbedderModel(model_name=model_name)
    embeddings = embedder.embed_batch(texts)

    vector_store = VectorStore()
    vector_store.build_index(embeddings, documents=chunks)
    index_path = run_dir / "vector.index"
    vector_store.save_index(str(index_path))

    _write_jsonl(run_dir / "documents.cleaned.jsonl", cleaned_documents)
    _write_jsonl(run_dir / "chunks.jsonl", chunks)
    _write_json(run_dir / "stats.json", {"num_documents": len(cleaned_documents), "num_chunks": len(chunks)})

    manifest = {
        "run_id": run_id,
        "created_at_utc": now.isoformat(),
        "config": build_config,
        "artifacts": {
            "index_path": str(index_path),
            "index_meta_path": str(index_path) + ".meta.json",
            "cleaned_documents_path": str(run_dir / "documents.cleaned.jsonl"),
            "chunks_path": str(run_dir / "chunks.jsonl"),
            "stats_path": str(run_dir / "stats.json"),
        },
        "counts": {
            "num_documents": len(cleaned_documents),
            "num_chunks": len(chunks),
            "num_failures": len(failures),
        },
        "failures": failures,
    }
    _write_json(run_dir / "manifest.json", manifest)
    _write_json(output_root / "latest_manifest.json", manifest)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build baseline RAG artifacts offline.")
    parser.add_argument("--data-dir", default="data/raw", help="Directory with source docs.")
    parser.add_argument("--output-root", default="data/processed/runs", help="Directory for build artifacts.")
    parser.add_argument("--app-config", default="configs/app.yaml", help="Application config path.")
    parser.add_argument("--model-config", default="configs/model.yaml", help="Model config path.")
    args = parser.parse_args()

    run_dir = build_artifacts(
        data_dir=Path(args.data_dir),
        output_root=Path(args.output_root),
        app_config_path=Path(args.app_config),
        model_config_path=Path(args.model_config),
    )
    print(f"Build completed: {run_dir}")


def build_and_write_latest_manifest(
    data_dir: str = "data/raw",
    output_root: str = "data/processed/runs",
    app_config: str = "configs/app.yaml",
    model_config: str = "configs/model.yaml",
    embedder: EmbedderModel | None = None,
) -> Path:
    """Convenience wrapper used by API fallback paths."""
    return build_artifacts(
        data_dir=Path(data_dir),
        output_root=Path(output_root),
        app_config_path=Path(app_config),
        model_config_path=Path(model_config),
        embedder=embedder,
    )


if __name__ == "__main__":
    main()
