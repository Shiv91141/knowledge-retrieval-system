"""
Run query-level cross-validation for reranker fine-tuning and evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evaluation.evaluate import DEFAULT_METRICS, evaluate_run as _evaluate_run
from evaluation.trec_io import write_qrels, write_run
from retrieval.embedder import EmbedderModel
from retrieval.lexical_retriever import BM25Retriever
from retrieval.retrieve import retrieve_rerank_candidates
from retrieval.vector_store import VectorStore
from training.train_reranker import train_reranker

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


def _load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must be a JSON object")
    return payload


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"{path} line {line_no} must be a JSON object")
            rows.append(row)
    return rows


def _mean_metric_dicts(metric_dicts: list[dict[str, float]]) -> dict[str, float]:
    if not metric_dicts:
        return {}
    keys = metric_dicts[0].keys()
    return {
        key: float(sum(metrics.get(key, 0.0) for metrics in metric_dicts) / len(metric_dicts))
        for key in keys
    }


def _metric_deltas(
    baseline: dict[str, float],
    finetuned: dict[str, float],
) -> dict[str, float]:
    return {
        key: float(finetuned.get(key, 0.0) - baseline.get(key, 0.0))
        for key in baseline.keys()
        if key in finetuned
    }


def _read_yaml(path: str | Path) -> dict[str, Any]:
    if yaml is None:
        return {}
    file_path = Path(path)
    if not file_path.exists():
        return {}
    with file_path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    return payload if isinstance(payload, dict) else {}


def _normalize_manifest_artifact_path(path: str | Path) -> str:
    return str(Path(str(path).replace("\\", "/")))


def _normalize_model_ref(value: str | Path) -> str:
    raw = str(value).strip()
    path_like = Path(raw)
    if path_like.exists():
        return str(path_like)
    return raw.replace("\\", "/")


class FoldScorer:
    def __init__(self, model_dir: str | Path, max_length: int = 512, batch_size: int = 16) -> None:
        model_ref = _normalize_model_ref(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(model_ref)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_ref)
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    def score(self, query: str, texts: list[str]) -> list[float]:
        scores: list[float] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch_texts = texts[start : start + self.batch_size]
                encoded = self.tokenizer(
                    [query] * len(batch_texts),
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                logits = self.model(**encoded).logits.view(-1)
                scores.extend(float(value) for value in logits.detach().cpu().tolist())
        return scores


def _build_eval_queries_and_qrels(fold_dir: Path) -> tuple[dict[str, str], dict[str, dict[str, int]], int]:
    eval_rows = _load_jsonl(fold_dir / "eval_rows.jsonl")
    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}
    for row in eval_rows:
        qid = str(row.get("query_id", "")).strip()
        if not qid:
            continue
        queries[qid] = str(row.get("query", ""))
        qrels.setdefault(qid, {})[str(row.get("chunk_id"))] = int(row.get("relevance", 0))
    return queries, qrels, len(eval_rows)


def _init_retrieval_runtime(
    manifest_path: str | Path,
    model_config_path: str | Path,
    app_config_path: str | Path,
) -> dict[str, Any]:
    manifest = _load_json(manifest_path)
    model_config = _read_yaml(model_config_path)
    app_config = _read_yaml(app_config_path)

    index_path = manifest.get("artifacts", {}).get("index_path")
    if not index_path:
        raise ValueError("Manifest does not contain artifacts.index_path")
    index_path = _normalize_manifest_artifact_path(index_path)

    retrieval_cfg = app_config.get("retrieval", {}) if isinstance(app_config.get("retrieval"), dict) else {}
    embedding_model = (
        manifest.get("config", {}).get("embedding_model")
        or (model_config.get("embedder", {}) if isinstance(model_config.get("embedder"), dict) else {}).get("model_name")
        or "sentence-transformers/all-MiniLM-L6-v2"
    )

    store = VectorStore()
    store.load_index(str(index_path))

    lexical = BM25Retriever()
    lexical.fit(store.documents)

    embedder = EmbedderModel(model_name=str(embedding_model))
    return {
        "embedder": embedder,
        "vector_store": store,
        "lexical_retriever": lexical,
        "rerank_dense_k": int(retrieval_cfg.get("reranker_dense_k", 30)),
        "rerank_sparse_k": int(retrieval_cfg.get("reranker_sparse_k", 30)),
        "rerank_candidate_k": int(retrieval_cfg.get("reranker_top_k", 50)),
        "term_boost": float(retrieval_cfg.get("dense_term_boost", 0.25)),
    }


def _evaluate_fold(
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    model_dir: str | Path,
    fold_output_dir: Path,
    metrics: list[str],
    max_length: int,
    batch_size: int,
    run_name: str,
    retrieval_runtime: dict[str, Any],
    top_k: int,
) -> dict[str, Any]:
    scorer = FoldScorer(model_dir=model_dir, max_length=max_length, batch_size=batch_size)
    run: dict[str, list[tuple[str, float]]] = {}
    embedder = retrieval_runtime["embedder"]
    vector_store = retrieval_runtime["vector_store"]
    lexical_retriever = retrieval_runtime["lexical_retriever"]

    for qid, query in queries.items():
        query_embedding = embedder.embed(query)
        candidates = retrieve_rerank_candidates(
            query_embedding=query_embedding,
            query_text=query,
            dense_k=int(retrieval_runtime["rerank_dense_k"]),
            sparse_k=int(retrieval_runtime["rerank_sparse_k"]),
            max_candidates=int(retrieval_runtime["rerank_candidate_k"]),
            term_boost=float(retrieval_runtime["term_boost"]),
            vector_store=vector_store,
            lexical_retriever=lexical_retriever,
        )
        texts = [
            str(doc.get("text", "") if isinstance(doc, dict) else doc)
            for doc, _ in candidates
        ]
        scores = scorer.score(query=query, texts=texts)
        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: item[1],
            reverse=True,
        )
        ranked_docs: list[tuple[str, float]] = []
        seen_doc_ids: set[str] = set()
        for (doc, _retrieval_score), score in ranked:
            if isinstance(doc, dict):
                doc_id = doc.get("global_chunk_id")
                if doc_id is None:
                    doc_id = doc.get("chunk_uid")
            else:
                doc_id = None
            if doc_id is None:
                continue
            doc_id_str = str(doc_id)
            if doc_id_str in seen_doc_ids:
                continue
            seen_doc_ids.add(doc_id_str)
            ranked_docs.append((doc_id_str, float(score)))
            if len(ranked_docs) >= top_k:
                break
        run[qid] = ranked_docs

    fold_output_dir.mkdir(parents=True, exist_ok=True)
    qrels_path = fold_output_dir / "qrels.txt"
    run_path = fold_output_dir / f"run_{run_name}.txt"
    write_qrels(qrels_path, qrels)
    write_run(run_path, run, run_name=run_name)

    backend, fold_metrics = _evaluate_run(
        qrels=qrels,
        run={qid: {doc_id: score for doc_id, score in docs} for qid, docs in run.items()},
        metrics=metrics,
    )
    return {
        "backend": backend,
        "metrics": fold_metrics,
        "qrels_path": str(qrels_path),
        "run_path": str(run_path),
        "num_eval_queries": len(qrels),
        "num_eval_rows": int(sum(len(rows) for rows in qrels.values())),
    }


def run_reranker_cv(
    cv_dir: str | Path,
    output_root: str | Path,
    config_path: str | Path = "configs/reranker_lora.yaml",
    manifest_path: str | Path = "data/processed/runs/latest_manifest.json",
    app_config_path: str | Path = "configs/app.yaml",
    model_config_path: str | Path = "configs/model.yaml",
    metrics: list[str] | None = None,
    skip_existing: bool = False,
    top_k: int = 10,
) -> dict[str, Any]:
    metrics = metrics or list(DEFAULT_METRICS)
    cv_root = Path(cv_dir)
    manifest = _load_json(cv_root / "manifest.json")
    output_root_path = Path(output_root)
    output_root_path.mkdir(parents=True, exist_ok=True)
    train_config = _read_yaml(config_path)
    model_config = _read_yaml(model_config_path)
    retrieval_runtime = _init_retrieval_runtime(
        manifest_path=manifest_path,
        model_config_path=model_config_path,
        app_config_path=app_config_path,
    )

    max_length = int(train_config.get("max_length", 512))
    batch_size = int(train_config.get("eval_batch_size", train_config.get("batch_size", 16)))
    base_model_name = str(
        train_config.get("model_name")
        or (model_config.get("reranker", {}) if isinstance(model_config.get("reranker"), dict) else {}).get("model_name")
        or "cross-encoder/ms-marco-MiniLM-L-12-v2"
    )

    fold_reports: list[dict[str, Any]] = []
    aggregate_baseline_metrics: list[dict[str, float]] = []
    aggregate_finetuned_metrics: list[dict[str, float]] = []
    aggregate_delta_metrics: list[dict[str, float]] = []

    for fold_item in manifest.get("folds_detail", []):
        fold_num = int(fold_item["fold"])
        fold_dir = cv_root / f"fold_{fold_num}"
        fold_output_dir = output_root_path / f"fold_{fold_num}"
        model_dir = fold_output_dir / "model_artifacts"
        fold_queries, fold_qrels, eval_row_count = _build_eval_queries_and_qrels(fold_dir)

        train_summary_path = model_dir / "train_summary.json"
        if not (skip_existing and train_summary_path.exists()):
            train_result = train_reranker(
                train_pairs_path=fold_dir / "train_pairs.jsonl",
                output_dir=model_dir,
                config_path=config_path,
            )
        else:
            train_result = None

        baseline_report = _evaluate_fold(
            queries=fold_queries,
            qrels=fold_qrels,
            model_dir=base_model_name,
            fold_output_dir=fold_output_dir / "baseline_eval",
            metrics=metrics,
            max_length=max_length,
            batch_size=batch_size,
            run_name="rerank_baseline",
            retrieval_runtime=retrieval_runtime,
            top_k=top_k,
        )
        finetuned_report = _evaluate_fold(
            queries=fold_queries,
            qrels=fold_qrels,
            model_dir=model_dir / "model",
            fold_output_dir=fold_output_dir / "finetuned_eval",
            metrics=metrics,
            max_length=max_length,
            batch_size=batch_size,
            run_name="rerank_finetuned",
            retrieval_runtime=retrieval_runtime,
            top_k=top_k,
        )
        deltas = _metric_deltas(baseline_report["metrics"], finetuned_report["metrics"])
        aggregate_baseline_metrics.append(baseline_report["metrics"])
        aggregate_finetuned_metrics.append(finetuned_report["metrics"])
        aggregate_delta_metrics.append(deltas)
        fold_reports.append(
            {
                "fold": fold_num,
                "train": train_result.__dict__ if train_result is not None else {"skipped": True, "output_dir": str(model_dir)},
                "eval_query_ids": sorted(fold_queries.keys()),
                "eval_row_count": eval_row_count,
                "baseline_eval": baseline_report,
                "finetuned_eval": finetuned_report,
                "delta": deltas,
            }
        )

    report = {
        "cv_dir": str(cv_root),
        "output_root": str(output_root_path),
        "config_path": str(config_path),
        "manifest_path": str(manifest_path),
        "app_config_path": str(app_config_path),
        "model_config_path": str(model_config_path),
        "metrics": metrics,
        "num_folds": len(fold_reports),
        "base_model_name": base_model_name,
        "top_k": top_k,
        "folds": fold_reports,
        "aggregate": {
            "baseline_mean_metrics": _mean_metric_dicts(aggregate_baseline_metrics),
            "finetuned_mean_metrics": _mean_metric_dicts(aggregate_finetuned_metrics),
            "mean_delta_metrics": _mean_metric_dicts(aggregate_delta_metrics),
        },
    }
    report_path = output_root_path / "cv_report.json"
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate reranker with query-level CV.")
    parser.add_argument(
        "--cv-dir",
        default="data/training/reranker_cv",
        help="Directory containing CV fold data",
    )
    parser.add_argument(
        "--output-root",
        default="experiments/reranker_cv",
        help="Directory for fold models and reports",
    )
    parser.add_argument(
        "--config",
        default="configs/reranker_lora.yaml",
        help="Path to reranker training config",
    )
    parser.add_argument(
        "--manifest",
        default="data/processed/runs/latest_manifest.json",
        help="Path to retrieval manifest for loading the full corpus index",
    )
    parser.add_argument(
        "--app-config",
        default="configs/app.yaml",
        help="Path to app retrieval config",
    )
    parser.add_argument(
        "--model-config",
        default="configs/model.yaml",
        help="Path to model config",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Final top-k docs to evaluate after reranking full-corpus candidates",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(DEFAULT_METRICS),
        help="Metrics to aggregate across folds",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip re-training folds that already have saved train summary",
    )
    args = parser.parse_args()
    report = run_reranker_cv(
        cv_dir=args.cv_dir,
        output_root=args.output_root,
        config_path=args.config,
        manifest_path=args.manifest,
        app_config_path=args.app_config,
        model_config_path=args.model_config,
        metrics=args.metrics,
        skip_existing=args.skip_existing,
        top_k=args.top_k,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
