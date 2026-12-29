"""Formatting helpers for memory observations and transcripts."""
from __future__ import annotations

import json
from typing import Any


def clip(value: Any, max_chars: int) -> Any:
    """Truncate string or JSON-serialized payloads safely."""
    if isinstance(value, str):
        if len(value) <= max_chars:
            return value
        return value[: max(0, max_chars - 16)] + "... [truncated]"
    serialized = json.dumps(value, ensure_ascii=False, default=str)
    if len(serialized) <= max_chars:
        return value
    return serialized[: max(0, max_chars - 16)] + "... [truncated]"


def transcript(messages: list[Any], max_chars: int = 12_000) -> str:
    """Render a compact text transcript of harness memory messages."""
    lines: list[str] = []
    for msg in messages:
        role = getattr(msg, "role", "message")
        name = getattr(msg, "name", None)
        header = f"[{role}:{name}]" if name else f"[{role}]"
        lines.append(f"{header} {getattr(msg, 'content', '')}")
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        return joined[: max(0, max_chars - 16)] + "... [truncated]"
    return joined
