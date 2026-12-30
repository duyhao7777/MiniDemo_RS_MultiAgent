"""Interactive end-to-end tester: User -> Interpreter -> Mock Manager -> Responder."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agents.interpreter import (
    ALL_BEAUTY_DOMAIN,
    DEFAULT_GEMINI_MODEL,
    InterpreterAgent,
    make_interpreter_node,
)
from agents.interpreter.llm import load_agent_env
from agents.responder import ResponderAgent, make_responder_node
from experiments.mock_conversations import MOCK_CATALOG, get_items_by_ids


def _strip_empty(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned = {k: _strip_empty(v) for k, v in value.items()}
        return {k: v for k, v in cleaned.items() if v not in (None, [], {})}
    if isinstance(value, list):
        return [_strip_empty(v) for v in value]
    return value


def _item_blob(item: dict[str, Any]) -> str:
    attr_text = " ".join(f"{k} {v}" for k, v in (item.get("attributes") or {}).items())
    return " ".join(
        [
            item.get("title", ""),
            item.get("brand", ""),
            item.get("category", ""),
            item.get("reason", ""),
            " ".join(item.get("evidence") or []),
            attr_text,
        ]
    ).lower()


def mock_manager(state: dict[str, Any]) -> dict[str, Any]:
    """Simple Vietnamese-friendly Mock Manager backed by the 10-item MOCK_CATALOG."""
    req = state["interpreted_request"]
    intent = req["intent"]

    if intent == "feedback":
        sig = req.get("feedback_signal") or {}
        parts = []
        if sig.get("target_item_names"):
            parts.append(f"sản phẩm: {', '.join(sig['target_item_names'])}")
        elif sig.get("target_item_ids"):
            parts.append(f"sản phẩm: {', '.join(sig['target_item_ids'])}")
        if sig.get("liked_aspects"):
            parts.append(f"ưu tiên: {', '.join(sig['liked_aspects'])}")
        if sig.get("disliked_aspects"):
            parts.append(f"tránh: {', '.join(sig['disliked_aspects'])}")
        if not parts and sig.get("reason"):
            parts.append(str(sig["reason"]))
        return {
            "feedback_summary": "; ".join(parts) if parts else "Đã ghi nhận sở thích của bạn.",
            "recommended_items": [],
        }

    if intent in ("clarify", "chitchat", "out_of_scope"):
        return {"recommended_items": []}

    resolved_ids = (req.get("references") or {}).get("resolved_item_ids") or []
    if resolved_ids and intent in ("compare", "ask_detail"):
        matched = get_items_by_ids(resolved_ids)
        if matched:
            return {"recommended_items": matched}

    filters = req.get("filters") or {}
    price_min = filters.get("price_min")
    price_max = filters.get("price_max")
    category = (filters.get("category") or "").lower().strip()
    brand = (filters.get("brand") or "").lower().strip()
    include_terms = [t.lower() for t in (filters.get("include_features") or [])]
    exclude_terms = [t.lower() for t in (filters.get("exclude_features") or [])]
    top_k = filters.get("top_k") or 3

    query_tokens = [
        tok.strip(",.?!")
        for tok in (req.get("search_query") or "").lower().split()
        if len(tok.strip(",.?!")) >= 2
    ]

    scored: list[tuple[int, dict[str, Any]]] = []
    for item in MOCK_CATALOG:
        price = item["price"]
        if price_min is not None and price < price_min:
            continue
        if price_max is not None and price > price_max:
            continue
        if brand and brand not in item.get("brand", "").lower():
            continue

        blob = _item_blob(item)

        # Basic exclusion check for fragrance/scent in Vietnamese mock catalog
        if any(term in ("mùi", "mùi hương", "hương liệu", "fragrance", "scent") for term in exclude_terms):
            if (item.get("attributes") or {}).get("khong_mui") is False:
                continue

        points = 0
        if category and category in item.get("category", "").lower():
            points += 3
        for term in include_terms:
            if term in blob:
                points += 2
        for tok in query_tokens:
            if tok in blob:
                points += 1

        if points > 0 or (not query_tokens and not include_terms and not category):
            scored.append((points, item))

    scored.sort(key=lambda pair: (pair[0], pair[1].get("score", 0.0)), reverse=True)
    return {"recommended_items": [item for _, item in scored[:top_k]]}


def _print_help() -> None:
    print(
        "\nLệnh hỗ trợ:\n"
        "  /catalog   Xem 10 sản phẩm mẫu trong Mock Catalog\n"
        "  /state     Xem chat_history & last_recommended_items đang lưu\n"
        "  /compact   Bật/tắt ẩn field null/rỗng khi in output Interpreter\n"
        "  /reset     Xóa phiên hội thoại (bắt đầu lại từ đầu)\n"
        "  /help      Hiện hướng dẫn\n"
        "  /quit      Thoát\n"
    )


def _show_catalog() -> None:
    print("\nDanh sách 10 sản phẩm mẫu (MOCK_CATALOG):")
    for idx, item in enumerate(MOCK_CATALOG, start=1):
        print(
            f"  {idx:2d}. {item['item_id']} | {item['title']} "
            f"({item['category']}, {item['price']} {item['currency']}, {item['rating']}/5)"
        )
    print()


def _show_state(history: list[dict[str, str]], last_items: list[dict[str, Any]]) -> None:
    print(f"\nchat_history: {len(history)} tin nhắn")
    for idx, msg in enumerate(history[-6:], start=1):
        preview = msg["content"].replace("\n", " ")[:90]
        print(f"  {idx}. [{msg['role']}] {preview}")
    print(f"last_recommended_items: {[it['item_id'] for it in last_items]}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive full-pipeline chat tester.")
    parser.add_argument("--model", default=None, help="Override model for both agents.")
    parser.add_argument("--compact", action="store_true", help="Compact Interpreter JSON output.")
    args = parser.parse_args()

    load_agent_env()
    interp_model = (
        args.model
        or os.getenv("INTERPRETER_MODEL")
        or os.getenv("GEMINI_MODEL")
        or os.getenv("MODEL")
        or DEFAULT_GEMINI_MODEL
    )
    resp_model = (
        args.model
        or os.getenv("RESPONDER_MODEL")
        or os.getenv("GEMINI_MODEL")
        or os.getenv("MODEL")
        or DEFAULT_GEMINI_MODEL
    )

    interpreter = InterpreterAgent.from_env(default_domain=ALL_BEAUTY_DOMAIN, model=args.model)
    responder = ResponderAgent.from_env(model=args.model)
    interpreter_node = make_interpreter_node(interpreter)
    responder_node = make_responder_node(responder)

    print("=" * 72)
    print("FULL PIPELINE CHAT TESTER: User -> Interpreter -> Mock Manager -> Responder")
    print(f"Interpreter model : {interp_model}")
    print(f"Responder model   : {resp_model}")
    print(f"Catalog mẫu       : {len(MOCK_CATALOG)} sản phẩm tiếng Việt")
    print("=" * 72)
    _print_help()

    chat_history: list[dict[str, str]] = []
    last_recommended_items: list[dict[str, Any]] = []
    compact = bool(args.compact)

    while True:
        try:
            user_text = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nThoát.")
            break

        if not user_text:
            continue
        if user_text.lower() in ("/quit", "/exit", "exit", "quit"):
            print("Thoát.")
            break
        if user_text == "/help":
            _print_help()
            continue
        if user_text == "/catalog":
            _show_catalog()
            continue
        if user_text == "/state":
            _show_state(chat_history, last_recommended_items)
            continue
        if user_text == "/compact":
            compact = not compact
            print(f"Chế độ compact: {'BẬT' if compact else 'TẮT'}\n")
            continue
        if user_text == "/reset":
            chat_history.clear()
            last_recommended_items.clear()
            print("Đã xóa phiên hội thoại.\n")
            continue

        state: dict[str, Any] = {
            "user_message": user_text,
            "user_id": "interactive_user",
            "chat_history": list(chat_history),
            "last_recommended_items": list(last_recommended_items),
        }

        t0 = time.perf_counter()
        state.update(interpreter_node(state))
        t_interp = time.perf_counter() - t0

        state.update(mock_manager(state))

        t1 = time.perf_counter()
        state.update(responder_node(state))
        t_resp = time.perf_counter() - t1

        interpreted = state["interpreted_request"]
        shown_interp = _strip_empty(interpreted) if compact else interpreted
        print(f"\n[1. INTERPRETER | {t_interp:.2f}s | fallback={interpreted['used_fallback']}]")
        print(json.dumps(shown_interp, ensure_ascii=False, indent=2))

        matched_ids = [it["item_id"] for it in state.get("recommended_items", [])]
        print(f"\n[2. MOCK MANAGER] items={matched_ids}")
        if state.get("feedback_summary"):
            print(f"    feedback_summary={state['feedback_summary']}")

        resp = state["response"]
        print(
            f"\n[3. RESPONDER | {t_resp:.2f}s | mode={resp['mode']} | "
            f"grounded={resp['grounding_verified']} | fallback={resp['used_fallback']}]"
        )
        print(state["final_answer"])
        if resp.get("suggested_followups"):
            print(f"Gợi ý hỏi tiếp: {resp['suggested_followups']}")
        print(f"[Tổng thời gian: {t_interp + t_resp:.2f}s]\n")

        # Update session memory for next turn
        chat_history.append({"role": "user", "content": user_text})
        chat_history.append({"role": "assistant", "content": state["final_answer"]})
        if resp.get("display_items"):
            last_recommended_items = resp["display_items"]


if __name__ == "__main__":
    main()
