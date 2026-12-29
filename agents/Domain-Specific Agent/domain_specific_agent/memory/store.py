"""Short-term memory: structured messages and clipped JSON tool observations."""
from __future__ import annotations

from dataclasses import dataclass
import json

from domain_specific_agent.memory.formatting import clip
from domain_specific_agent.schemas import ToolObservation


@dataclass(frozen=True)
class Message:
    """Lightweight stdlib message used by the harness context & memory."""

    role: str
    content: str
    name: str | None = None


class Memory:
    """Short-term memory replayed into context across bounded harness steps."""

    def __init__(
        self,
        max_observation_chars: int = 6_000,
        keep_recent_messages: int = 8,
    ) -> None:
        self.max_observation_chars = max_observation_chars
        self.keep_recent_messages = keep_recent_messages
        self.messages: list[Message] = []

    def add(self, role: str, content: str, *, name: str | None = None) -> Message:
        msg = Message(role=role, content=content, name=name)
        self.messages.append(msg)
        return msg

    def add_observation(self, tool_name: str, observation: ToolObservation) -> Message:
        """Append a JSON observation, clipping overlong payloads while keeping valid JSON."""
        content = json.dumps(observation.to_dict(), ensure_ascii=False, default=str)
        if len(content) > self.max_observation_chars:
            limit = max(100, self.max_observation_chars - 300)
            clipped = ToolObservation(
                ok=observation.ok,
                tool=observation.tool,
                result=clip(observation.result, limit) if observation.result is not None else None,
                error=clip(observation.error, limit) if observation.error else observation.error,
            )
            content = json.dumps(clipped.to_dict(), ensure_ascii=False, default=str)
        return self.add("tool", content, name=tool_name)

    def recent_messages(self) -> list[Message]:
        if len(self.messages) <= self.keep_recent_messages + 1:
            return list(self.messages)
        return [self.messages[0], *self.messages[-self.keep_recent_messages :]]
