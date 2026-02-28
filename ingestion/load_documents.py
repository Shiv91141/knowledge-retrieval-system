"""
Document loading module for PDF, markdown, and text files.
"""
from typing import Dict, List, Tuple
import os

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

            documents.append(
                {
                    "path": file_path,
                    "file_name": name,
                    "extension": ext,
                    "text": content,
                }
            )
    return documents, failures
