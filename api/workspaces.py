"""Temporary, isolated workspaces for anonymous visitors."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
import ipaddress
import logging
import os
import re
import secrets
import shutil
import threading
import time
from typing import Deque

from fastapi import Request, Response

from api.document_store import DocumentRegistry, IndexStatusStore
from retrieval.lexical_retriever import BM25Retriever
from retrieval.vector_store import VectorStore


WORKSPACE_ID_PATTERN = re.compile(r"^[a-f0-9]{64}$")
_LOGGER = logging.getLogger(__name__)


class WorkspaceError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass
class WorkspaceState:
    workspace_id: str
    root_dir: Path
    registry: DocumentRegistry
    index_status: IndexStatusStore
    manifest_path: Path
    runs_dir: Path
    vector_store: VectorStore = field(default_factory=VectorStore)
    lexical_retriever: BM25Retriever = field(default_factory=BM25Retriever)
    index_ready: bool = False
    last_access_monotonic: float = field(default_factory=time.monotonic)
    rebuild_lock: threading.Lock = field(default_factory=threading.Lock)
    data_lock: threading.RLock = field(default_factory=threading.RLock)
    request_windows: dict[str, Deque[float]] = field(default_factory=lambda: defaultdict(deque))


def _env_int(name: str, default: int) -> int:
    try:
        return max(int(os.getenv(name, str(default))), 1)
    except ValueError:
        return default


def _env_nonnegative_int(name: str, default: int) -> int:
    try:
        return max(int(os.getenv(name, str(default))), 0)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class WorkspaceManager:
    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.cookie_name = os.getenv("WORKSPACE_COOKIE_NAME", "rag_workspace")
        self.cookie_secure = _env_bool("WORKSPACE_COOKIE_SECURE", True)
        self.max_active_workspaces = _env_int("WORKSPACE_MAX_ACTIVE", 5)
        self.max_documents = _env_int("WORKSPACE_MAX_DOCUMENTS", 100)
        self.max_source_bytes = _env_int("WORKSPACE_MAX_SOURCE_BYTES", 100 * 1024 * 1024)
        self.max_index_bytes = _env_int("WORKSPACE_MAX_INDEX_BYTES", 500 * 1024 * 1024)
        self.workspace_ttl_seconds = _env_int("WORKSPACE_TTL_SECONDS", 60 * 60)
        self.cleanup_interval_seconds = _env_int("WORKSPACE_CLEANUP_INTERVAL_SECONDS", 5 * 60)
        self.creation_limit = _env_int("WORKSPACE_MAX_CREATIONS_PER_IP", 3)
        self.creation_window_seconds = _env_int("WORKSPACE_CREATION_WINDOW_SECONDS", 60 * 60)
        self.ip_request_limit = _env_int("WORKSPACE_MAX_REQUESTS_PER_IP_PER_MINUTE", 120)
        self.ip_request_window_seconds = 60
        self.trusted_proxy_hops = _env_nonnegative_int("TRUSTED_PROXY_HOPS", 0)
        self.max_concurrent_rebuilds = min(
            _env_int("WORKSPACE_MAX_CONCURRENT_REBUILDS", 1), 2
        )
        self._states: dict[str, WorkspaceState] = {}
        self._creation_windows: dict[str, Deque[float]] = defaultdict(deque)
        self._ip_request_windows: dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.RLock()
        self._rebuild_semaphore = threading.BoundedSemaphore(self.max_concurrent_rebuilds)

    def _client_ip(self, request: Request) -> str:
        socket_ip = request.client.host if request.client else "unknown"
        if self.trusted_proxy_hops == 0:
            return socket_ip
        forwarded = request.headers.get("x-forwarded-for", "")
        addresses = [value.strip() for value in forwarded.split(",") if value.strip()]
        if len(addresses) < self.trusted_proxy_hops:
            return socket_ip
        candidate = addresses[-self.trusted_proxy_hops]
        try:
            ipaddress.ip_address(candidate)
        except ValueError:
            return socket_ip
        return candidate

    @staticmethod
    def _valid_workspace_id(value: str | None) -> bool:
        return bool(value and WORKSPACE_ID_PATTERN.fullmatch(value))

    def _new_workspace(self, client_ip: str) -> WorkspaceState:
        now = time.monotonic()
        creations = self._creation_windows[client_ip]
        while creations and now - creations[0] >= self.creation_window_seconds:
            creations.popleft()
        if not creations:
            self._creation_windows.pop(client_ip, None)
            creations = self._creation_windows[client_ip]
        if len(creations) >= self.creation_limit:
            raise WorkspaceError(429, "Workspace creation rate limit reached. Try again later.")
        if len(self._states) >= self.max_active_workspaces:
            raise WorkspaceError(503, "Workspace capacity is full. Try again shortly.")

        workspace_id = secrets.token_hex(32)
        root_dir = self.root_dir / workspace_id
        registry = DocumentRegistry(root_dir, root_dir / "document_registry.json")
        state = WorkspaceState(
            workspace_id=workspace_id,
            root_dir=root_dir,
            registry=registry,
            index_status=IndexStatusStore(root_dir / "index_status.json"),
            manifest_path=root_dir / "runs" / "latest_manifest.json",
            runs_dir=root_dir / "runs",
        )
        self._states[workspace_id] = state
        creations.append(now)
        return state

    def resolve(self, request: Request, response: Response) -> WorkspaceState:
        workspace_id = request.cookies.get(self.cookie_name)
        client_ip = self._client_ip(request)
        with self._lock:
            now = time.monotonic()
            requests = self._ip_request_windows[client_ip]
            while requests and now - requests[0] >= self.ip_request_window_seconds:
                requests.popleft()
            if not requests:
                self._ip_request_windows.pop(client_ip, None)
                requests = self._ip_request_windows[client_ip]
            if len(requests) >= self.ip_request_limit:
                raise WorkspaceError(429, "Request rate limit reached. Try again shortly.")
            requests.append(now)
            state = self._states.get(workspace_id or "") if self._valid_workspace_id(workspace_id) else None
            if state is None:
                state = self._new_workspace(client_ip)
            response.set_cookie(
                key=self.cookie_name,
                value=state.workspace_id,
                max_age=self.workspace_ttl_seconds,
                path="/",
                httponly=True,
                secure=self.cookie_secure,
                samesite="none" if self.cookie_secure else "lax",
            )
            state.last_access_monotonic = time.monotonic()
            return state

    def check_rate_limit(self, state: WorkspaceState, action: str) -> None:
        limits = {"upload": 5, "import": 3, "rebuild": 5, "query": 60}
        now = time.monotonic()
        with state.data_lock:
            requests = state.request_windows[action]
            while requests and now - requests[0] >= 60:
                requests.popleft()
            if len(requests) >= limits[action]:
                raise WorkspaceError(429, f"{action.capitalize()} rate limit reached. Try again shortly.")
            requests.append(now)

    def remaining_document_capacity(self, state: WorkspaceState) -> tuple[int, int]:
        documents = state.registry.list_documents()
        document_count = len(documents)
        total_bytes = sum(document.size_bytes for document in documents)
        return self.max_documents - document_count, self.max_source_bytes - total_bytes

    def ensure_document_capacity(self, state: WorkspaceState, incoming_bytes: int = 0) -> tuple[int, int]:
        remaining_documents, remaining_bytes = self.remaining_document_capacity(state)
        if remaining_documents <= 0:
            raise WorkspaceError(413, "Workspace document limit reached.")
        if incoming_bytes > remaining_bytes:
            raise WorkspaceError(413, "Workspace source storage limit reached.")
        return remaining_documents, remaining_bytes

    def acquire_rebuild(self, state: WorkspaceState) -> None:
        with self._lock:
            if self._states.get(state.workspace_id) is not state:
                raise WorkspaceError(503, "Workspace is no longer active. Try again.")
            if not state.rebuild_lock.acquire(blocking=False):
                raise WorkspaceError(409, "Index rebuild is already in progress for this workspace")
            if not self._rebuild_semaphore.acquire(blocking=False):
                state.rebuild_lock.release()
                raise WorkspaceError(503, "Index rebuild capacity is full. Try again shortly.")

    def release_rebuild(self, state: WorkspaceState) -> None:
        with self._lock:
            if state.rebuild_lock.locked():
                state.rebuild_lock.release()
                self._rebuild_semaphore.release()

    def cleanup_expired(self) -> int:
        now = time.monotonic()
        expired: list[WorkspaceState] = []
        with self._lock:
            for client_ip, requests in list(self._ip_request_windows.items()):
                while requests and now - requests[0] >= self.ip_request_window_seconds:
                    requests.popleft()
                if not requests:
                    del self._ip_request_windows[client_ip]
            for client_ip, creations in list(self._creation_windows.items()):
                while creations and now - creations[0] >= self.creation_window_seconds:
                    creations.popleft()
                if not creations:
                    del self._creation_windows[client_ip]
            for workspace_id, state in list(self._states.items()):
                if now - state.last_access_monotonic < self.workspace_ttl_seconds:
                    continue
                if state.rebuild_lock.locked():
                    continue
                expired.append(state)
                del self._states[workspace_id]
        for state in expired:
            try:
                shutil.rmtree(state.root_dir)
            except OSError:
                _LOGGER.exception("Failed to remove expired workspace %s", state.workspace_id)
        return len(expired)

    def purge_startup_workspaces(self) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        for child in self.root_dir.iterdir():
            if child.is_dir() and self._valid_workspace_id(child.name):
                shutil.rmtree(child)

    def active_workspace_count(self) -> int:
        with self._lock:
            return len(self._states)
