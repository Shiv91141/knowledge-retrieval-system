"""
Document loading module for PDF, markdown, and text files.
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import os
import re

def load_pdf(file_path: str) -> str:
    """Load and extract text from PDF files."""
    try:
        from pypdf import PdfReader
    except ImportError:  # pragma: no cover - import guard
        try:
            from PyPDF2 import PdfReader  # type: ignore
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError(
                "PDF support requires 'pypdf' (recommended) or 'PyPDF2'."
            ) from exc

    reader = PdfReader(file_path)
    extracted = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        extracted.append(page_text)
    return "\n".join(extracted).strip()


def load_text(file_path: str) -> str:
    """Load text from .txt files."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
        return file.read().strip()


def load_markdown(file_path: str) -> str:
    """Load content from markdown files."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
        return file.read().strip()


def load_all_from_directory(folder_path: str) -> List[Dict]:
    """Load supported documents from a directory tree."""
    documents, _ = load_all_from_directory_with_report(folder_path)
    return documents


def load_all_from_directory_with_report(folder_path: str) -> Tuple[List[Dict], List[Dict]]:
    """Load supported documents and return (documents, failures)."""
    documents: List[Dict] = []
    failures: List[Dict] = []
    for root, _, files in os.walk(folder_path):
        for name in files:
            file_path = os.path.join(root, name)
            _, ext = os.path.splitext(name.lower())
            try:
                if ext == ".pdf":
                    content = load_pdf(file_path)
                elif ext == ".txt":
                    content = load_text(file_path)
                elif ext in {".md", ".markdown"}:
                    content = load_markdown(file_path)
                else:
                    continue
            except Exception as exc:
                failures.append(
                    {
                        "path": file_path,
                        "file_name": name,
                        "extension": ext,
                        "error": str(exc),
                    }
                )
                continue

            if not content:
                continue

            title = extract_document_title(content, file_path)

            documents.append(
                {
                    "path": file_path,
                    "file_name": name,
                    "extension": ext,
                    "title": title,
                    "text": content,
                }
            )
    return documents, failures


def extract_document_title(text: str, file_path: str) -> str:
    """Extract best-effort title from frontmatter/title heading/file name."""
    if not text:
        return os.path.splitext(os.path.basename(file_path))[0]

    # Frontmatter title
    frontmatter_match = re.match(r"\A\s*---\s*\n(.*?)\n---\s*\n?", text, flags=re.S)
    if frontmatter_match:
        block = frontmatter_match.group(1)
        title_match = re.search(r"(?mi)^\s*title\s*:\s*[\"']?(.*?)[\"']?\s*$", block)
        if title_match and title_match.group(1).strip():
            return title_match.group(1).strip()

    # First markdown H1
    heading_match = re.search(r"(?m)^\s*#\s+(.+?)\s*$", text)
    if heading_match and heading_match.group(1).strip():
        return heading_match.group(1).strip()

    # File stem fallback
    stem = os.path.splitext(os.path.basename(file_path))[0]
    return re.sub(r"[_\-]+", " ", stem).strip().title() or "Unknown Document"
