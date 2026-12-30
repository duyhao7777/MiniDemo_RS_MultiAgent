"""LangGraph node adapter for the Responder agent."""

from __future__ import annotations

from typing import Any, Callable

from .agent import ResponderAgent
from .schemas import RecommendedItem, ResponderInput


def _normalize_item(raw: Any) -> RecommendedItem:
    if isinstance(raw, RecommendedItem):
        return raw
    if not isinstance(raw, dict):
        return RecommendedItem(item_id=str(raw), title=str(raw))

    data = dict(raw)
    if "item_id" not in data and "id" in data:
        data["item_id"] = str(data.pop("id"))
    if "title" not in data and "name" in data:
        data["title"] = str(data.pop("name"))
    data.setdefault("item_id", "unknown")
    data.setdefault("title", data["item_id"])
    return RecommendedItem.model_validate(data)


def _extract_interpreted_dict(state: dict[str, Any]) -> dict[str, Any] | None:
    raw = state.get("interpreted_request")
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if hasattr(raw, "model_dump"):
        return raw.model_dump()
    return None


def _normalize_history(raw_history: Any) -> list[dict[str, str]]:
    if not raw_history:
        return []
    result: list[dict[str, str]] = []
    for entry in raw_history:
        if isinstance(entry, dict) and "role" in entry and "content" in entry:
            result.append({"role": str(entry["role"]), "content": str(entry["content"])})
        elif hasattr(entry, "model_dump"):
            dumped = entry.model_dump()
            if "role" in dumped and "content" in dumped:
                result.append({"role": str(dumped["role"]), "content": str(dumped["content"])})
        elif hasattr(entry, "type") and hasattr(entry, "content"):
            role_map = {"human": "user", "ai": "assistant", "system": "system"}
            mapped = role_map.get(getattr(entry, "type"))
            if mapped:
                result.append({"role": mapped, "content": str(getattr(entry, "content"))})
    return result


def make_responder_node(
    agent: ResponderAgent,
    *,
    output_key: str = "response",
    text_output_key: str = "final_answer",
    as_dict: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return a LangGraph node function that formats Manager state for the User.

    Reads optional state keys:
    - ``interpreted_request`` (dict or Pydantic model from Interpreter)
    - ``user_message``
    - ``recommended_items``
    - ``clarifying_questions``
    - ``feedback_summary``
    - ``reflection_notes``
    - ``domain_notes``
    - ``search_summary``
    - ``tool_outputs``
    - ``user_profile_summary``
    - ``chat_history`` (or ``messages``)
    - ``error_message``
    """

    def responder_node(state: dict[str, Any]) -> dict[str, Any]:
        interpreted = _extract_interpreted_dict(state) or {}
        user_query = (
            state.get("user_message")
            or interpreted.get("raw_query")
            or interpreted.get("rewritten_query")
            or ""
        )
        language = state.get("language") or interpreted.get("language") or "vi"
        if language not in ("vi", "en"):
            language = "vi"

        intent = state.get("intent") or interpreted.get("intent") or "recommend"
        clarifying_questions = (
            state.get("clarifying_questions")
            or interpreted.get("clarifying_questions")
            or []
        )

        raw_domain = state.get("domain_context")
        if isinstance(raw_domain, dict):
            domain_name = raw_domain.get("domain_name", "general_ecommerce")
        elif hasattr(raw_domain, "domain_name"):
            domain_name = getattr(raw_domain, "domain_name")
        else:
            domain_name = state.get("domain_name", "general_ecommerce")

        raw_items = state.get("recommended_items") or []
        items = [_normalize_item(item) for item in raw_items]

        raw_history = state.get("chat_history") or state.get("messages")
        inp = ResponderInput(
            user_query=str(user_query),
            intent=str(intent),
            language=language,
            domain_name=str(domain_name),
            interpreted_request=interpreted or None,
            recommended_items=items,
            clarifying_questions=list(clarifying_questions),
            feedback_summary=state.get("feedback_summary"),
            reflection_notes=state.get("reflection_notes"),
            domain_notes=state.get("domain_notes"),
            search_summary=state.get("search_summary"),
            tool_outputs=list(state.get("tool_outputs") or []),
            user_profile_summary=state.get("user_profile_summary"),
            chat_history=_normalize_history(raw_history),
            error_message=state.get("error_message"),
        )
        output = agent.run(inp)
        return {
            output_key: output.model_dump() if as_dict else output,
            text_output_key: output.message,
        }

    return responder_node
