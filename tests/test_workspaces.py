import re
import time

import pytest
from fastapi import Request, Response

from api.workspaces import WorkspaceError, WorkspaceManager


def _request(*, client_ip="192.0.2.1", cookie=None, headers=None):
    request_headers = list(headers or [])
    if cookie:
        request_headers.append((b"cookie", cookie.encode("ascii")))
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/",
            "raw_path": b"/",
            "query_string": b"",
            "headers": request_headers,
            "client": (client_ip, 1234),
            "server": ("testserver", 80),
        }
    )


def test_workspace_cookie_is_server_generated_validated_and_refreshed(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_COOKIE_SECURE", "false")
    manager = WorkspaceManager(tmp_path)
    response = Response()

    workspace = manager.resolve(_request(), response)
    cookie_header = response.headers["set-cookie"]
    cookie_id = re.search(r"rag_workspace=([a-f0-9]{64})", cookie_header).group(1)

    assert workspace.workspace_id == cookie_id
    assert "httponly" in cookie_header.lower()
    assert "samesite=lax" in cookie_header.lower()
    assert "max-age=3600" in cookie_header.lower()

    refreshed_response = Response()
    refreshed = manager.resolve(
        _request(cookie=f"rag_workspace={cookie_id}"), refreshed_response
    )
    assert refreshed is workspace
    assert "set-cookie" in refreshed_response.headers

    invalid_response = Response()
    invalid = manager.resolve(
        _request(cookie="rag_workspace=../" + "a" * 60), invalid_response
    )
    assert invalid.workspace_id != cookie_id


def test_production_cookie_uses_secure_cross_site_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_COOKIE_SECURE", "true")
    manager = WorkspaceManager(tmp_path)
    response = Response()

    manager.resolve(_request(), response)

    cookie_header = response.headers["set-cookie"].lower()
    assert "secure" in cookie_header
    assert "samesite=none" in cookie_header


def test_client_ip_uses_configured_proxy_hops(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "2")
    manager = WorkspaceManager(tmp_path)
    request = _request(
        client_ip="10.0.0.8",
        headers=[(b"x-forwarded-for", b"203.0.113.4, 198.51.100.5")],
    )

    assert manager._client_ip(request) == "203.0.113.4"


def test_client_ip_ignores_forwarded_header_without_trusted_proxies(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "0")
    manager = WorkspaceManager(tmp_path)
    request = _request(
        client_ip="10.0.0.8",
        headers=[(b"x-forwarded-for", b"203.0.113.4")],
    )

    assert manager._client_ip(request) == "10.0.0.8"


def test_workspace_creation_limit_is_per_ip(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_MAX_CREATIONS_PER_IP", "1")
    manager = WorkspaceManager(tmp_path)
    manager.resolve(_request(), Response())

    with pytest.raises(WorkspaceError) as error:
        manager.resolve(_request(), Response())

    assert error.value.status_code == 429


def test_active_workspace_capacity_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_MAX_ACTIVE", "1")
    manager = WorkspaceManager(tmp_path)
    manager.resolve(_request(), Response())

    with pytest.raises(WorkspaceError) as error:
        manager.resolve(_request(client_ip="192.0.2.2"), Response())

    assert error.value.status_code == 503


def test_request_rate_limit_is_per_ip(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_MAX_REQUESTS_PER_IP_PER_MINUTE", "1")
    manager = WorkspaceManager(tmp_path)
    workspace = manager.resolve(_request(), Response())

    with pytest.raises(WorkspaceError) as error:
        manager.resolve(
            _request(cookie=f"rag_workspace={workspace.workspace_id}"), Response()
        )

    assert error.value.status_code == 429


def test_global_rebuild_limit_and_cleanup_respect_held_lock(tmp_path):
    manager = WorkspaceManager(tmp_path)
    first = manager.resolve(_request(), Response())
    second = manager.resolve(_request(client_ip="192.0.2.2"), Response())
    assert first.root_dir != second.root_dir
    assert first.registry.registry_path != second.registry.registry_path
    manager.acquire_rebuild(first)

    with pytest.raises(WorkspaceError) as error:
        manager.acquire_rebuild(second)
    assert error.value.status_code == 503

    first.last_access_monotonic = time.monotonic() - manager.workspace_ttl_seconds - 1
    assert manager.cleanup_expired() == 0
    assert first.root_dir.exists()

    manager.release_rebuild(first)
    assert manager.cleanup_expired() == 1
    assert not first.root_dir.exists()


def test_startup_purge_removes_only_workspace_directories(tmp_path):
    workspaces_root = tmp_path / "data" / "workspaces"
    workspace_id = "a" * 64
    workspace_dir = workspaces_root / workspace_id
    workspace_dir.mkdir(parents=True)
    unrelated_dir = workspaces_root / "keep-this"
    unrelated_dir.mkdir()
    raw_corpus = tmp_path / "data" / "raw" / "source.txt"
    raw_corpus.parent.mkdir(parents=True)
    raw_corpus.write_text("existing global corpus", encoding="utf-8")

    WorkspaceManager(workspaces_root).purge_startup_workspaces()

    assert not workspace_dir.exists()
    assert unrelated_dir.exists()
    assert raw_corpus.exists()


def test_global_rebuild_concurrency_is_capped_at_two(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_MAX_CONCURRENT_REBUILDS", "10")

    assert WorkspaceManager(tmp_path).max_concurrent_rebuilds == 2
