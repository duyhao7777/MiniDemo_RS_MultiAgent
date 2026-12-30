"""Memory: observation clipping keeps valid JSON; compaction preserves recent tool pairs."""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, ToolMessage

from agents.item.memory import Memory
from agents.item.schemas import ToolObservation

from helpers import FINAL, ScriptedModel, ai_text, ai_tools, tool_call


def test_memory_truncates_long_observation_but_keeps_valid_json() -> None:
    memory = Memory(max_observation_chars=300)
    observation = ToolObservation(ok=True, tool="get_product", result="x" * 5_000)

    message = memory.add_observation("call_1", "get_product", observation)

    assert len(message.content) <= 300
    parsed = json.loads(message.content)
    assert parsed["ok"] is True
    assert parsed["result"].endswith("[truncated]")


def test_memory_compacts_old_messages_into_summary() -> None:
    memory = Memory(compact_after_messages=4, keep_recent_messages=3)
    memory.add(HumanMessage(content="task gốc"))

    first = ai_tools(tool_call("get_product", {"product_id": "P001"}))
    memory.add(first)
    memory.add(
        ToolMessage(content='{"ok": true}', tool_call_id=first.tool_calls[0]["id"], name="get_product")
    )

    second = ai_tools(tool_call("compute_item_vector", {"product_id": "P001"}))
    memory.add(second)
    memory.add(
        ToolMessage(
            content='{"ok": true}', tool_call_id=second.tool_calls[0]["id"], name="compute_item_vector"
        )
    )

    model = ScriptedModel([ai_text("Đã gọi get_product và compute_item_vector cho P001.")], FINAL)
    assert memory.needs_compact()
    assert memory.compact(model) is True

    # Keep the original task + summary + the latest AI/Tool pair (never split a tool call).
    assert [type(message).__name__ for message in memory.messages] == [
        "HumanMessage",
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
    ]
    assert "<conversation_summary>" in memory.messages[1].content
    assert memory.messages[2].tool_calls[0]["args"] == {"product_id": "P001"}
