from __future__ import annotations

import json
from pathlib import Path


def load_queries(path: str | Path) -> dict[str, str]:
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"{file_path} must be a qid-keyed JSON object")
    queries = {str(qid): str(text) for qid, text in payload.items()}
    if not queries:
        raise ValueError(f"{file_path} is empty")
    return queries


def write_queries(path: str | Path, queries: dict[str, str]) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(queries, file, ensure_ascii=True, indent=2)


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    file_path = Path(path)
    qrels: dict[str, dict[str, int]] = {}
    with file_path.open("r", encoding="utf-8") as file:
        for line_no, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(f"Invalid qrels line {line_no} in {file_path}: '{line}'")
            qid, _, doc_id, rel = parts
            qrels.setdefault(str(qid), {})[str(doc_id)] = int(rel)
    if not qrels:
        raise ValueError(f"{file_path} is empty")
    return qrels


def write_qrels(path: str | Path, qrels: dict[str, dict[str, int]]) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for qid in sorted(qrels.keys()):
        for doc_id, rel in sorted(qrels[qid].items(), key=lambda item: item[0]):
            lines.append(f"{qid} 0 {doc_id} {int(rel)}")
    file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_run(path: str | Path) -> dict[str, dict[str, float]]:
    file_path = Path(path)
    run: dict[str, dict[str, float]] = {}
    with file_path.open("r", encoding="utf-8") as file:
        for line_no, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(f"Invalid run line {line_no} in {file_path}: '{line}'")
            qid, _, doc_id, _, score, _ = parts
            run.setdefault(str(qid), {})[str(doc_id)] = float(score)
    if not run:
        raise ValueError(f"{file_path} is empty")
    return run


def write_run(path: str | Path, run: dict[str, list[tuple[str, float]]], run_name: str) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for qid in sorted(run.keys()):
        for rank, (doc_id, score) in enumerate(run[qid], start=1):
            lines.append(f"{qid} Q0 {doc_id} {rank} {float(score):.10f} {run_name}")
    file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
