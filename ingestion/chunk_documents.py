"""
Document chunking logic with configurable chunk size and overlap.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any, Dict, List

from .clean_text import clean_text

def chunk_text(text: str, chunk_size: int = 512, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks."""
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    tokens = text.split()
    if not tokens:
        return []

    chunks: List[str] = []
    start = 0
    step = chunk_size - overlap
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk = " ".join(tokens[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def _is_heading(line: str) -> bool:
    return bool(re.match(r"^\s{0,3}#{1,6}\s+\S", line))


def _is_primary_heading(line: str) -> bool:
    return bool(re.match(r"^\s{0,3}#{1,3}\s+\S", line))


def _is_list_item(line: str) -> bool:
    return bool(re.match(r"^\s*(?:[-*+]|\d+[.)])\s+\S", line))


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return "|" in stripped and len(stripped) >= 3


def _token_len(text: str) -> int:
    return len(text.split())


def _tail_tokens(text: str, n: int) -> str:
    if n <= 0:
        return ""
    tokens = text.split()
    if not tokens:
        return ""
    return " ".join(tokens[-n:])


def _merge_small_chunks(chunks: list[str], min_tokens: int, max_tokens: int) -> list[str]:
    if not chunks:
        return []
    merged: list[str] = []
    buffer = ""
    for chunk in chunks:
        candidate = (buffer + "\n\n" + chunk).strip() if buffer else chunk.strip()
        if _token_len(candidate) <= max_tokens:
            buffer = candidate
            if _token_len(buffer) >= min_tokens:
                merged.append(buffer)
                buffer = ""
        else:
            if buffer:
                merged.append(buffer)
            buffer = chunk.strip()

    if buffer:
        if merged and _token_len(buffer) < min_tokens and _token_len(merged[-1] + "\n\n" + buffer) <= max_tokens:
            merged[-1] = (merged[-1] + "\n\n" + buffer).strip()
        else:
            merged.append(buffer)
    return merged


def _split_by_primary_headings(text: str, default_section_title: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    if not lines:
        return []
    sections: list[tuple[str, str]] = []
    current: list[str] = []
    current_title = default_section_title

    for line in lines:
        if _is_primary_heading(line):
            if current:
                section = "\n".join(current).strip()
                if section:
                    sections.append((current_title, section))
            current_title = _strip_heading_prefix(line.strip()) or default_section_title
            current = [line]
            continue
        current.append(line)

    if current:
        section = "\n".join(current).strip()
        if section:
            sections.append((current_title, section))
    return sections


def _pack_blocks(blocks: list[str], chunk_size: int, overlap: int) -> list[str]:
    if not blocks:
        return []
    chunks: list[str] = []
    buffer = ""
    for block in blocks:
        if _token_len(block) > chunk_size:
            if buffer.strip():
                chunks.append(buffer.strip())
                buffer = ""
            chunks.extend(chunk_text(block, chunk_size=chunk_size, overlap=overlap))
            continue

        merged = (buffer + "\n\n" + block).strip() if buffer.strip() else block.strip()
        if _token_len(merged) <= chunk_size:
            buffer = merged
            continue

        if buffer.strip():
            chunks.append(buffer.strip())
            overlap_text = _tail_tokens(buffer, overlap)
            buffer = ((overlap_text + " " + block).strip() if overlap_text else block.strip())
        else:
            chunks.extend(chunk_text(block, chunk_size=chunk_size, overlap=overlap))

    if buffer.strip():
        chunks.append(buffer.strip())
    return chunks


def _strip_heading_prefix(text: str) -> str:
    return re.sub(r"^\s*#{1,6}\s+", "", text).strip()


def _derive_document_title(text: str, source: str, metadata: dict[str, Any]) -> str:
    meta_title = str(metadata.get("title", "")).strip() if isinstance(metadata, dict) else ""
    if meta_title:
        return meta_title
    heading = re.search(r"(?m)^\s*#\s+(.+?)\s*$", text)
    if heading:
        title = _strip_heading_prefix(heading.group(0))
        if title:
            return title
    stem = Path(source).stem
    return re.sub(r"[_\-]+", " ", stem).strip().title() or "Unknown Document"


def _derive_section_title(chunk_text_value: str, document_title: str) -> str:
    heading = re.search(r"(?m)^\s*#{1,3}\s+(.+?)\s*$", chunk_text_value)
    if heading:
        title = _strip_heading_prefix(heading.group(0))
        if title:
            return title
    return document_title


def _is_low_signal_chunk(text: str) -> bool:
    token_count = _token_len(text)
    if token_count < 40:
        return True
    lowered = text.lower()
    if lowered.count("cat <<eof") >= 2:
        return True
    if lowered.count("```") >= 4 and token_count < 120:
        return True
    alnum = sum(1 for c in text if c.isalnum())
    non_space = sum(1 for c in text if not c.isspace()) or 1
    if (alnum / non_space) < 0.45 and token_count < 120:
        return True
    words = [w.lower() for w in re.findall(r"[a-zA-Z0-9]+", text)]
    if len(words) >= 20:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.18:
            return True
    return False


def chunk_text_structure_aware(
    text: str,
    default_section_title: str,
    chunk_size: int = 512,
    overlap: int = 50,
    min_tokens: int = 200,
    max_tokens: int = 350,
) -> list[str]:
    """
    Split text using markdown-like structure:
    - Prefer section boundaries by headings
    - Keep list/table blocks intact
    - Preserve code fences as independent blocks
    """
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    sections = _split_by_primary_headings(text, default_section_title=default_section_title)
    if not sections:
        return []

    all_chunks: list[tuple[str, str]] = []
    for section_title, section in sections:
        blocks: list[str] = []
        lines = section.splitlines()
        current: list[str] = []
        in_code = False
        current_mode = "paragraph"

        def flush() -> None:
            nonlocal current, current_mode
            if current:
                candidate = "\n".join(current).strip()
                if candidate:
                    blocks.append(candidate)
            current = []
            current_mode = "paragraph"

        for line in lines:
            stripped = line.strip()

            if stripped.startswith("```"):
                if not in_code:
                    flush()
                    in_code = True
                    current_mode = "code"
                    current.append(line)
                else:
                    current.append(line)
                    flush()
                    in_code = False
                continue

            if in_code:
                current.append(line)
                continue

            if _is_heading(line):
                flush()
                current_mode = "paragraph"
                current.append(stripped)
                continue

            if not stripped:
                if len(current) == 1 and _is_heading(current[0]):
                    continue
                flush()
                continue

            mode = "paragraph"
            if _is_list_item(line):
                mode = "list"
            elif _is_table_line(line):
                mode = "table"

            if current and mode != current_mode:
                flush()

            current_mode = mode
            current.append(line)

        flush()

        if not blocks:
            section_chunks = chunk_text(section, chunk_size=chunk_size, overlap=overlap)
        else:
            section_chunks = _pack_blocks(blocks, chunk_size=chunk_size, overlap=overlap)
        section_chunks = _merge_small_chunks(section_chunks, min_tokens=min_tokens, max_tokens=max_tokens)
        all_chunks.extend((section_title, c) for c in section_chunks)

    return all_chunks


def chunk_documents(documents: list[Any], **kwargs) -> list[Dict[str, Any]]:
    """Process multiple documents into chunks."""
    chunk_size = int(kwargs.get("chunk_size", 512))
    overlap = int(kwargs.get("overlap", 50))
    min_tokens = int(kwargs.get("min_tokens", 200))
    max_tokens = int(kwargs.get("max_tokens", 350))
    apply_cleaning = kwargs.get("clean", True)
    strategy = kwargs.get("strategy", "structure")

    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if min_tokens <= 0:
        raise ValueError("min_tokens must be positive")
    if min_tokens > max_tokens:
        raise ValueError("min_tokens must be <= max_tokens")
    chunks: List[Dict[str, Any]] = []
    global_chunk_id = 0
    for doc in documents:
        if isinstance(doc, dict):
            text = doc.get("text", "")
            source = doc.get("path") or doc.get("file_name") or "unknown"
            metadata = {k: v for k, v in doc.items() if k != "text"}
        else:
            text = str(doc)
            source = "unknown"
            metadata = {}

        if apply_cleaning:
            text = clean_text(text)
        if not text:
            continue

        document_id = metadata.get("doc_hash")
        if not document_id:
            document_id = hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:16]

        document_title = _derive_document_title(text, source, metadata)

        if strategy == "window":
            generated_chunk_pairs = [(document_title, c) for c in chunk_text(text, chunk_size=chunk_size, overlap=overlap)]
        else:
            generated_chunk_pairs = chunk_text_structure_aware(
                text,
                default_section_title=document_title,
                chunk_size=max_tokens,
                overlap=overlap,
                min_tokens=min_tokens,
                max_tokens=max_tokens,
            )

        for idx, (section_title, chunk) in enumerate(generated_chunk_pairs):
            section_title = section_title or _derive_section_title(chunk, document_title)
            if _is_low_signal_chunk(chunk):
                continue
            prefixed_text = f"Document: {document_title}\nSection: {section_title}\n\n{chunk}"
            chunks.append(
                {
                    "text": prefixed_text,
                    "chunk_id": idx,
                    "global_chunk_id": global_chunk_id,
                    "chunk_uid": f"{document_id}:{idx}",
                    "source": source,
                    "metadata": metadata,
                    "chunking_strategy": strategy,
                    "document_title": document_title,
                    "section_title": section_title,
                }
            )
            global_chunk_id += 1
    return chunks
