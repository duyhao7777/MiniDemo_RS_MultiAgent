"""LangGraph node adapter for the Interpreter agent."""

from __future__ import annotations

from typing import Any, Callable, Optional

from .agent import InterpreterAgent
from .schemas import ChatMessage, DomainContext, InterpreterInput


def _normalize_history(raw_history: Any) -> list[ChatMessage]:
    if not raw_history:
        return []
    messages: list[ChatMessage] = []
    for entry in raw_history:
        if isinstance(entry, ChatMessage):
            messages.append(entry)
        elif isinstance(entry, dict) and "role" in entry and "content" in entry:
            role = entry["role"]
            if role in ("user", "assistant", "system"):
                messages.append(ChatMessage(role=role, content=str(entry["content"])))
        elif hasattr(entry, "type") and hasattr(entry, "content"):
            role_map = {"human": "user", "ai": "assistant", "system": "system"}
            mapped = role_map.get(getattr(entry, "type"))
            if mapped:
                messages.append(
                    ChatMessage(role=mapped, content=str(getattr(entry, "content")))
                )
    return messages


def _extract_user_message(state: dict[str, Any], input_key: str) -> str:
    value = state.get(input_key)
    if isinstance(value, str) and value.strip():
        return value
    # Compatibility with LangGraph MessagesState (`state["messages"]`)
    raw_messages = state.get("messages") or []
    for msg in reversed(raw_messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            return str(msg.get("content", ""))
        if hasattr(msg, "type") and getattr(msg, "type") == "human":
            return str(getattr(msg, "content", ""))
    return str(value) if value is not None else ""


def make_interpreter_node(
    agent: InterpreterAgent,
    *,
    input_key: str = "user_message",
    output_key: str = "interpreted_request",
    as_dict: bool = True,
    domain_context: Optional[DomainContext] = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return a LangGraph node function that reads ``state`` and writes ``output_key``.

    Expected optional state keys:
    - ``user_message`` (or latest human message in ``messages``)
    - ``user_id``
    - ``session_id``
    - ``chat_history`` (or ``messages``)
    - ``last_recommended_items``
    - ``domain_context``
    """

    def interpreter_node(state: dict[str, Any]) -> dict[str, Any]:
        user_message = _extract_user_message(state, input_key)
        raw_history = state.get("chat_history")
        if raw_history is None and state.get("messages"):
            # Exclude the current trailing message if it duplicates user_message
            all_msgs = _normalize_history(state.get("messages"))
            if all_msgs and all_msgs[-1].role == "user" and all_msgs[-1].content.strip() == user_message.strip():
                history = all_msgs[:-1]
            else:
                history = all_msgs
        else:
            history = _normalize_history(raw_history)

        raw_domain = state.get("domain_context")
        if isinstance(raw_domain, DomainContext):
            resolved_domain = raw_domain
        elif isinstance(raw_domain, dict):
            resolved_domain = DomainContext.model_validate(raw_domain)
        else:
            resolved_domain = domain_context or agent.default_domain

        inp = InterpreterInput(
            user_message=user_message,
            user_id=state.get("user_id"),
            session_id=state.get("session_id"),
            chat_history=history,
            last_recommended_items=state.get("last_recommended_items") or [],
            domain_context=resolved_domain,
        )
        result = agent.run(inp)
        return {output_key: result.model_dump() if as_dict else result}

    return interpreter_node
