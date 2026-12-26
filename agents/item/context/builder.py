"""Context engineering: choose what the model sees on each loop step."""

from __future__ import annotations

from langchain_core.messages import AnyMessage, SystemMessage

from ..memory import Memory


def build_context(memory: Memory, system_prompt: str) -> list[AnyMessage]:
    """Combine the system prompt and short-term memory into model messages."""
    return [
        SystemMessage(content=system_prompt), 
        *memory.messages
    ]
