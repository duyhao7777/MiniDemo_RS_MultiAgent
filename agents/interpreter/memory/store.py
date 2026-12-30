"""Short-term memory for Interpreter (history window + compact items + repair messages)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AnyMessage

from ..schemas import ChatMessage, InterpreterInput
from .formatting import clip


class Memory:
    """Holds session snapshot + reflection messages for one bounded Interpreter run."""

    def __init__(
        self,
        inp: InterpreterInput,
        *,
        history_window: int = 6,
        max_history_chars: int = 4_000,
        max_items_in_context: int = 10,
    ) -> None:
        self.inp = inp
        self.history_window = history_window
        self.max_history_chars = max_history_chars
        self.max_items_in_context = max_items_in_context
        self.feedback_messages: list[AnyMessage] = []

    def add_feedback(self, message: AnyMessage) -> None:
        """Append a completion-check feedback message for the next reflection step."""
        self.feedback_messages.append(message)

    def recent_history(self) -> list[dict[str, str]]:
        window: list[ChatMessage] = (
            self.inp.chat_history[-self.history_window :]
            if self.history_window > 0
            else []
        )
        items: list[dict[str, str]] = []
        used = 0
        for msg in reversed(window):
            content = clip(msg.content, self.max_history_chars)
            if used + len(content) > self.max_history_chars and items:
                break
            used += len(content)
            items.append({"role": msg.role, "content": content})
        items.reverse()
        return items

    def compact_items(self) -> list[dict[str, Any]]:
        trimmed: list[dict[str, Any]] = []
        for idx, item in enumerate(
            self.inp.last_recommended_items[: self.max_items_in_context], start=1
        ):
            entry: dict[str, Any] = {"position": idx}
            # Support both Cuong's data/items.csv keys (product_id, price_vnd) and generic keys
            for key in (
                "item_id",
                "product_id",
                "id",
                "title",
                "name",
                "brand",
                "category",
                "price",
                "price_vnd",
            ):
                if key in item and item[key] is not None:
                    entry[key] = item[key]
            trimmed.append(entry)
        return trimmed
