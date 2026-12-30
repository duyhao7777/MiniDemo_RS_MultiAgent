"""Formatting helpers for Interpreter memory & context."""

from __future__ import annotations

from typing import Any


def text_of(content: Any) -> str:
    """Normalize LangChain message content (str or list of blocks) into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for chunk in content:
            if isinstance(chunk, str):
                parts.append(chunk)
            elif isinstance(chunk, dict) and "text" in chunk:
                parts.append(str(chunk["text"]))
        return "\n".join(parts)
    return str(content)


def clip(text: str, max_chars: int) -> str:
    """Clip overly long text safely for context budgets."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 3)] + "..."
