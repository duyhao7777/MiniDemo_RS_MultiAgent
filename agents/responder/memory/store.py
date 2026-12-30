"""Short-term memory for Responder (recent history window + reflection messages)."""

from __future__ import annotations

from langchain_core.messages import AnyMessage

from ..schemas import ResponderInput
from .formatting import clip


class Memory:
    """Holds compact history + reflection feedback messages for one Responder run."""

    def __init__(
        self,
        inp: ResponderInput,
        *,
        history_window: int = 4,
        max_history_chars: int = 3_000,
    ) -> None:
        self.inp = inp
        self.history_window = history_window
        self.max_history_chars = max_history_chars
        self.feedback_messages: list[AnyMessage] = []

    def add_feedback(self, message: AnyMessage) -> None:
        self.feedback_messages.append(message)

    def recent_history(self) -> list[dict[str, str]]:
        window = (
            self.inp.chat_history[-self.history_window :]
            if self.history_window > 0
            else []
        )
        items: list[dict[str, str]] = []
        used = 0
        for msg in reversed(window):
            role = str(msg.get("role", "user"))
            content = clip(str(msg.get("content", "")), self.max_history_chars)
            if used + len(content) > self.max_history_chars and items:
                break
            used += len(content)
            items.append({"role": role, "content": content})
        items.reverse()
        return items
