"""Memory & state: short-term message history, observation clipping, and compaction."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage

from ..prompts import SUMMARIZER_PROMPT
from ..schemas import ToolObservation
from .formatting import clip, text_of, transcript


class Memory:
    """Short-term memory: messages replayed to the model on each loop step."""

    def __init__(
        self,
        max_observation_chars: int = 5_000,
        compact_after_messages: int = 24,
        keep_recent_messages: int = 6,
    ) -> None:
        self.max_observation_chars = max_observation_chars
        self.compact_after_messages = compact_after_messages
        self.keep_recent_messages = keep_recent_messages
        self.messages: list[AnyMessage] = []

    def add(self, message: AnyMessage) -> None:
        self.messages.append(message)

    def add_observation(
        self, tool_call_id: str, tool_name: str, observation: ToolObservation
    ) -> ToolMessage:
        """Append a JSON observation; overlong payloads are clipped while staying valid JSON."""
        content = observation.model_dump_json()
        if len(content) > self.max_observation_chars:
            limit = max(100, self.max_observation_chars - 300)
            clipped = ToolObservation(
                ok=observation.ok,
                tool=observation.tool,
                result=clip(observation.result, limit) if observation.result is not None else None,
                error=clip(observation.error, limit) if observation.error else observation.error,
            )
            content = clipped.model_dump_json()
        message = ToolMessage(content=content, tool_call_id=tool_call_id, name=tool_name)
        self.messages.append(message)
        return message

    def needs_compact(self) -> bool:
        return len(self.messages) > self.compact_after_messages

    def compact(self, model: Any) -> bool:
        """Summarize old messages, keeping the original task and the most recent messages."""
        if not self.needs_compact():
            return False
        split = max(1, len(self.messages) - self.keep_recent_messages)
        # Never split a ToolMessage from the AIMessage that issued its tool call.
        while split < len(self.messages) and isinstance(self.messages[split], ToolMessage):
            split += 1
        old, recent = self.messages[1:split], self.messages[split:]
        if not old:
            return False
        response = model.invoke(
            [
                SystemMessage(content=SUMMARIZER_PROMPT),
                HumanMessage(
                    content=f"<conversation>\n{transcript(old, max_chars=16_000)}\n</conversation>"
                ),
            ]
        )
        summary = text_of(getattr(response, "content", "")).strip()
        if not summary:
            return False
        self.messages = [
            self.messages[0],
            HumanMessage(content=f"<conversation_summary>\n{summary}\n</conversation_summary>"),
            *recent,
        ]
        return True
