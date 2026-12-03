"""Safe import of supported documentation files from GitHub archives."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen
import zipfile

from api.document_store import DocumentRegistry, SUPPORTED_EXTENSIONS


MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_FILES_PER_IMPORT = 500
MAX_TOTAL_BYTES = 50 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 60 * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 30
SKIPPED_DIRECTORIES = {".git", "node_modules", "vendor", "dist", "build", ".github", "tests"}


class GitHubImportError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class GitHubRepository:
    owner: str
    repository: str


def parse_repository_url(repo_url: str) -> GitHubRepository:
    parsed = urlparse(repo_url.strip())
    path_parts = [part for part in parsed.path.split("/") if part]
    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() != "github.com"
        or parsed.params
        or parsed.query
        or parsed.fragment
        or len(path_parts) != 2
    ):
        raise GitHubImportError(
            400,
            "repo_url must be an HTTPS GitHub repository URL in the form https://github.com/<owner>/<repo>",
        )
    return GitHubRepository(owner=path_parts[0], repository=path_parts[1])


def _github_request(url: str, token: str | None = None) -> Request:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "knowledge-retrieval-system"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return Request(url, headers=headers)


def _read_response(request: Request, *, max_bytes: int) -> bytes:
    try:
        with urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > max_bytes:
                raise GitHubImportError(413, "GitHub archive exceeds the download size limit")

            body = bytearray()
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    return bytes(body)
                body.extend(chunk)
                if len(body) > max_bytes:
                    raise GitHubImportError(413, "GitHub archive exceeds the download size limit")
    except GitHubImportError:
        raise
    except HTTPError as exc:
        if exc.code == 401:
            raise GitHubImportError(401, "GitHub token is invalid") from exc
        if exc.code == 403:
            raise GitHubImportError(403, "GitHub access was denied; provide a token with repository access") from exc
        if exc.code == 404:
            raise GitHubImportError(404, "Repository or branch was not found, or a private repository requires a valid token") from exc
        raise GitHubImportError(502, "GitHub could not complete the request") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise GitHubImportError(502, "GitHub is unreachable") from exc


def _default_branch(repository: GitHubRepository, token: str | None) -> str:
    metadata_url = f"https://api.github.com/repos/{repository.owner}/{repository.repository}"
    payload = _read_response(_github_request(metadata_url, token), max_bytes=1024 * 1024)
    try:
        import json

        branch = json.loads(payload.decode("utf-8")).get("default_branch")
    except (UnicodeDecodeError, ValueError, AttributeError) as exc:
        raise GitHubImportError(502, "GitHub returned invalid repository metadata") from exc
    if not isinstance(branch, str) or not branch:
        raise GitHubImportError(502, "GitHub did not provide a default branch")
    return branch


def _normalise_requested_paths(paths: list[str] | None) -> list[PurePosixPath]:
    if not paths:
        return []
    normalised: list[PurePosixPath] = []
    for path in paths:
        candidate = path.strip().replace("\\", "/").strip("/")
        pure_path = PurePosixPath(candidate)
        if not candidate or pure_path.is_absolute() or ".." in pure_path.parts:
            raise GitHubImportError(400, "paths must contain repository-relative file or folder paths")
        normalised.append(pure_path)
    return normalised


def _safe_member_path(name: str) -> PurePosixPath | None:
    path = PurePosixPath(name.replace("\\", "/"))
    if not name or path.is_absolute() or ".." in path.parts:
        return None
    return path


def _is_under_requested_path(path: PurePosixPath, requested_paths: list[PurePosixPath]) -> bool:
    if not requested_paths:
        return True
    return any(path == requested or requested in path.parents for requested in requested_paths)


def _has_skipped_directory(path: PurePosixPath) -> bool:
    return any(part.lower() in SKIPPED_DIRECTORIES for part in path.parts[:-1])


def _valid_text_content(content: bytes) -> bool:
    if not content or b"\x00" in content:
        return False
    try:
        content.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _valid_pdf_content(content: bytes) -> bool:
    if not content:
        return False
    try:
        from pypdf import PdfReader

        PdfReader(BytesIO(content))
    except Exception:
        return False
    return True


def _member_content(archive: zipfile.ZipFile, member: zipfile.ZipInfo) -> bytes:
    with archive.open(member, "r") as source:
        content = source.read(MAX_FILE_BYTES + 1)
    return content


def import_repository_documents(
    *,
    registry: DocumentRegistry,
    repo_url: str,
    branch: str | None,
    paths: list[str] | None,
    token: str | None,
    max_files: int = MAX_FILES_PER_IMPORT,
    max_total_bytes: int = MAX_TOTAL_BYTES,
) -> dict[str, Any]:
    repository = parse_repository_url(repo_url)
    selected_branch = branch.strip() if branch else _default_branch(repository, token)
    if not selected_branch:
        raise GitHubImportError(400, "branch must not be empty")
    requested_paths = _normalise_requested_paths(paths)

    if token:
        archive_url = (
            f"https://api.github.com/repos/{repository.owner}/{repository.repository}/zipball/{quote(selected_branch, safe='')}"
        )
    else:
        archive_url = (
            f"https://codeload.github.com/{repository.owner}/{repository.repository}/zip/refs/heads/{quote(selected_branch, safe='/')}"
        )
    archive_bytes = _read_response(_github_request(archive_url, token), max_bytes=MAX_DOWNLOAD_BYTES)

    skipped = {"unsupported_type": 0, "too_large": 0, "outside_paths": 0, "invalid_content": 0}
    imported = 0
    total_bytes = 0
    limit_reached = False
    try:
        archive = zipfile.ZipFile(BytesIO(archive_bytes))
    except zipfile.BadZipFile as exc:
        raise GitHubImportError(502, "GitHub returned an invalid repository archive") from exc

    with archive:
        for member in archive.infolist():
            member_path = _safe_member_path(member.filename)
            if member_path is None:
                raise GitHubImportError(400, "Repository archive contains an unsafe file path")
            if member.is_dir():
                continue

            # GitHub archives include one top-level directory; remove it before filtering.
            relative_parts = member_path.parts[1:]
            if not relative_parts:
                continue
            relative_path = PurePosixPath(*relative_parts)
            if _has_skipped_directory(relative_path):
                continue
            if not _is_under_requested_path(relative_path, requested_paths):
                skipped["outside_paths"] += 1
                continue
            extension = relative_path.suffix.lower()
            if extension not in SUPPORTED_EXTENSIONS:
                skipped["unsupported_type"] += 1
                continue
            if member.file_size > MAX_FILE_BYTES:
                skipped["too_large"] += 1
                continue
            if imported >= min(max_files, MAX_FILES_PER_IMPORT) or total_bytes + member.file_size > min(
                max_total_bytes, MAX_TOTAL_BYTES
            ):
                limit_reached = True
                break

            try:
                content = _member_content(archive, member)
            except (OSError, RuntimeError, zipfile.BadZipFile):
                skipped["invalid_content"] += 1
                continue
            if len(content) > MAX_FILE_BYTES:
                skipped["too_large"] += 1
                continue
            if extension in {".txt", ".md", ".markdown"}:
                valid = _valid_text_content(content)
            else:
                valid = _valid_pdf_content(content)
            if not valid:
                skipped["invalid_content"] += 1
                continue

            upload = SimpleNamespace(filename=relative_path.name, file=BytesIO(content))
            registry.save_upload(upload)
            imported += 1
            total_bytes += len(content)

    return {"imported": imported, "skipped": skipped, "limit_reached": limit_reached}
