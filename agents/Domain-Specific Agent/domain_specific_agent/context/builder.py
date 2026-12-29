"""Context engineering: combine system prompt and short-term memory per loop step."""
from __future__ import annotations

from domain_specific_agent.memory import Memory, Message


def build_context(memory: Memory, system_prompt: str) -> list[Message]:
    """Return ordered [system, ...memory] messages for the current harness step."""
    return [Message(role="system", content=system_prompt), *memory.recent_messages()]
