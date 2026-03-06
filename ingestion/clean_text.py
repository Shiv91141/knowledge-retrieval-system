"""
Text cleaning and preprocessing module.
"""
from __future__ import annotations

import re

def clean_text(text: str) -> str:
    """Apply basic cleaning to text."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = remove_frontmatter_and_markup(text)
    text = re.sub(r"[\x00-\x08\x0B-\x1F\x7F]", " ", text)
    text = normalize_whitespace(text)
    return text.strip()


def remove_frontmatter_and_markup(text: str) -> str:
    """Remove common documentation template noise before chunking."""
    if not text:
        return ""

    # Drop YAML frontmatter at the beginning of the document.
    text = re.sub(r"\A\s*---\s*\n.*?\n---\s*\n?", "", text, flags=re.S)
    # Remove HTML comments blocks.
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    # Remove Hugo/Jekyll-style shortcodes.
    text = re.sub(r"\{\{<[^{}]*>\}\}", " ", text)
    text = re.sub(r"\{\{%[^{}]*%\}\}", " ", text)
    # Remove metadata blocks that pollute retrieval.
    text = re.sub(
        r"(?ms)^\s*(reviewers|aliases|weights)\s*:\s*(?:.*(?:\n|$))(?:\s*-\s.*(?:\n|$)|\s{2,}.*(?:\n|$))*",
        "",
        text,
    )
    return text


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace in text."""
    if not text:
        return ""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text
