"""LangGraph node adapter for the Responder Agent Harness (compatible with ItemAgent output)."""

from __future__ import annotations

from typing import Any, Callable

from .agent import ResponderAgent
from .schemas import RecommendedItem, ResponderInput

_KNOWN_ITEM_FIELDS = frozenset(RecommendedItem.model_fields.keys())


def _normalize_item(raw: Any) -> RecommendedItem:
    if isinstance(raw, RecommendedItem):
        return raw
    if hasattr(raw, "model_dump"):
        raw = raw.model_dump()
    if not isinstance(raw, dict):
        return RecommendedItem(item_id=str(raw), title=str(raw))

    data = dict(raw)
    # Map Cuong's data/items.csv & ItemAgent.SimilarItem fields seamlessly
    if "item_id" not in data:
        if "product_id" in data:
            data["item_id"] = str(data.pop("product_id"))
        elif "id" in data:
            data["item_id"] = str(data.pop("id"))
    if "title" not in data and "name" in data:
        data["title"] = str(data.pop("name"))
    if "price" not in data and "price_vnd" in data:
        data["price"] = data.pop("price_vnd")
        data.setdefault("currency", "VND")
    if "score" not in data and "similarity" in data:
        data["score"] = data.pop("similarity")

    data.setdefault("item_id", "unknown")
    data.setdefault("title", data["item_id"])

    # Move unknown domain fields cleanly into attributes (respecting extra="forbid")
    attributes = dict(data.get("attributes") or {})
    cleaned: dict[str, Any] = {}
    for key, value in data.items():
        if key in _KNOWN_ITEM_FIELDS:
            cleaned[key] = value
        else:
            attributes[key] = value
    cleaned["attributes"] = attributes
    return RecommendedItem.model_validate(cleaned)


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
    run_output_key: str | None = "responder_run",
    as_dict: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return a LangGraph node function formatting Manager state (+ run trace) for the User."""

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
            domain_name = raw_domain.get("domain_name", "all_beauty")
        elif hasattr(raw_domain, "domain_name"):
            domain_name = getattr(raw_domain, "domain_name")
        else:
            domain_name = state.get("domain_name", "all_beauty")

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
        result = agent.run_with_trace(inp)
        update: dict[str, Any] = {
            output_key: result.output.model_dump() if as_dict else result.output,
            text_output_key: result.output.message,
        }
        if run_output_key:
            update[run_output_key] = result.run.model_dump() if as_dict else result.run
        return update

    return responder_node
