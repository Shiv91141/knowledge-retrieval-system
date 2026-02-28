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
    text = re.sub(r"[\x00-\x08\x0B-\x1F\x7F]", " ", text)
    text = normalize_whitespace(text)
    return text.strip()


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace in text."""
    if not text:
        return ""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text
