"""Message normalization and transcript rendering for summaries/extraction."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)


def text_of(content: Any) -> str:
    """Flatten message content (str or content-block list) into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(part for part in parts if part)
    return "" if content is None else str(content)


def transcript(messages: list[AnyMessage], max_chars: int | None = None) -> str:
    """Render the message history as tagged text for summarization/extraction."""
    lines: list[str] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            lines.append(f"<user>\n{text_of(message.content)}\n</user>")
        elif isinstance(message, AIMessage):
            text = text_of(message.content)
            if text:
                lines.append(f"<assistant>\n{text}\n</assistant>")
            for call in message.tool_calls:
                args = json.dumps(call.get("args", {}), ensure_ascii=False, default=str)
                lines.append(f'<tool_call name="{call.get("name", "")}">{args}</tool_call>')
        elif isinstance(message, ToolMessage):
            lines.append(
                f'<tool_result name="{message.name}">\n{message.content}\n</tool_result>'
            )
        elif isinstance(message, SystemMessage):
            lines.append(f"<system>\n{text_of(message.content)}\n</system>")
    text = "\n".join(lines)
    if max_chars and len(text) > max_chars:
        head = max_chars // 3
        text = (
            text[:head]
            + "\n… [trimmed in the middle] …\n"
            + text[-(max_chars - head - 40) :]
        )
    return text


def clip(value: Any, limit: int) -> str:
    text = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, default=str)
    )
    return text if len(text) <= limit else text[:limit] + " … [truncated]"
