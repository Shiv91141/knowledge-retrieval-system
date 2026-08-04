from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class StoredDocument:
    id: str
    file_name: str
    stored_name: str
    extension: str
    relative_path: str
    size_bytes: int
    uploaded_at_utc: str


class DocumentRegistry:
    def __init__(self, data_dir: str | Path, registry_path: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.registry_path = Path(registry_path)
        self.upload_dir = self.data_dir / "uploads"
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def _load(self) -> list[StoredDocument]:
        if not self.registry_path.exists():
            return []
        with self.registry_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, list):
            return []
        docs: list[StoredDocument] = []
        for row in payload:
            if not isinstance(row, dict):
                continue
            try:
                docs.append(StoredDocument(**row))
            except TypeError:
                continue
        return docs

    def _save(self, docs: list[StoredDocument]) -> None:
        with self.registry_path.open("w", encoding="utf-8") as file:
            json.dump([asdict(doc) for doc in docs], file, ensure_ascii=True, indent=2)

    def list_documents(self) -> list[StoredDocument]:
        docs = self._load()
        docs.sort(key=lambda doc: doc.uploaded_at_utc, reverse=True)
        return docs

    def save_upload(self, upload_file: Any) -> StoredDocument:
        original_name = Path(upload_file.filename or "").name
        if not original_name:
            raise ValueError("Uploaded file must have a name")
        extension = Path(original_name).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {extension or 'unknown'}")

        document_id = uuid4().hex
        stored_name = f"{document_id}{extension}"
        destination = self.upload_dir / stored_name

        upload_file.file.seek(0)
        with destination.open("wb") as output:
            shutil.copyfileobj(upload_file.file, output)

        stat = destination.stat()
        record = StoredDocument(
            id=document_id,
            file_name=original_name,
            stored_name=stored_name,
            extension=extension,
            relative_path=str(destination.relative_to(self.data_dir)).replace("\\", "/"),
            size_bytes=int(stat.st_size),
            uploaded_at_utc=utc_now_iso(),
        )
        docs = self._load()
        docs.append(record)
        self._save(docs)
        return record

    def delete_document(self, document_id: str) -> StoredDocument | None:
        docs = self._load()
        kept: list[StoredDocument] = []
        removed: StoredDocument | None = None
        for doc in docs:
            if doc.id == document_id and removed is None:
                removed = doc
                continue
            kept.append(doc)
        if removed is None:
            return None

        target = self.data_dir / Path(removed.relative_path)
        if target.exists():
            os.remove(target)
        self._save(kept)
        return removed


class IndexStatusStore:
    def __init__(self, status_path: str | Path) -> None:
        self.status_path = Path(status_path)
        self.status_path.parent.mkdir(parents=True, exist_ok=True)

    def read(self) -> dict[str, Any]:
        if not self.status_path.exists():
            return {
                "state": "idle",
                "last_started_at_utc": None,
                "last_completed_at_utc": None,
                "last_error": None,
                "active_run_dir": None,
                "manifest_path": None,
                "counts": None,
            }
        with self.status_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        return payload if isinstance(payload, dict) else {}

    def write(self, payload: dict[str, Any]) -> None:
        current = self.read()
        current.update(payload)
        with self.status_path.open("w", encoding="utf-8") as file:
            json.dump(current, file, ensure_ascii=True, indent=2)
