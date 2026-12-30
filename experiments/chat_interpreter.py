"""Interactive terminal tester for InterpreterAgent (turn-by-turn JSON inspection)."""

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
    DEFAULT_GEMINI_BASE_URL,
    DEFAULT_GEMINI_MODEL,
    ChatMessage,
    DomainContext,
    InterpreterAgent,
)
from agents.interpreter.llm import load_agent_env
from experiments.mock_conversations import MOCK_CATALOG, get_items_by_ids


def _print_help() -> None:
    print(
        "\nLệnh hỗ trợ:\n"
        "  /catalog                 Xem danh sách sản phẩm mẫu (để test tham chiếu)\n"
        "  /items <id1> <id2> ...   Gán last_recommended_items từ catalog mẫu\n"
        "  /items                   Xem last_recommended_items hiện tại\n"
        "  /items clear             Xóa last_recommended_items\n"
        "  /history                 Xem chat_history hiện tại\n"
        "  /compact                 Bật/tắt ẩn các field null/rỗng trong JSON\n"
        "  /reset                   Xóa toàn bộ session (history + items)\n"
        "  /help                    Hiện hướng dẫn này\n"
        "  /quit                    Thoát\n"
    )


def _strip_empty(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned = {k: _strip_empty(v) for k, v in value.items()}
        return {k: v for k, v in cleaned.items() if v not in (None, [], {})}
    if isinstance(value, list):
        return [_strip_empty(v) for v in value]
    return value


def _show_catalog() -> None:
    print("\nDanh sách item_id mẫu:")
    for item in MOCK_CATALOG:
        print(
            f"  - {item['item_id']}: {item['title']} "
            f"({item['category']}, {item['price']} {item['currency']})"
        )
    print("Ví dụ: /items B001SKIN01 B002SKIN02\n")


def _show_items(items: list[dict[str, Any]]) -> None:
    if not items:
        print("last_recommended_items đang trống.\n")
        return
    print("\nlast_recommended_items hiện tại:")
    for idx, item in enumerate(items, start=1):
        print(
            f"  {idx}. {item['item_id']} — {item['title']} "
            f"({item.get('price')} {item.get('currency', '')})"
        )
    print()


def _show_history(history: list[ChatMessage]) -> None:
    if not history:
        print("chat_history đang trống.\n")
        return
    print("\nchat_history hiện tại:")
    for idx, msg in enumerate(history, start=1):
        print(f"  {idx}. [{msg.role}] {msg.content}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive CLI to test InterpreterAgent.")
    parser.add_argument(
        "--model",
        default=None,
        help="Override model name (otherwise reads INTERPRETER_MODEL / MODEL from .env).",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help="Override reasoning_effort (e.g. low, medium, high, default).",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Hide null and empty fields in JSON output.",
    )
    parser.add_argument(
        "--generic-domain",
        action="store_true",
        help="Use generic DomainContext instead of ALL_BEAUTY_DOMAIN.",
    )
    parser.add_argument(
        "--stateless",
        action="store_true",
        help="Do not accumulate chat_history across turns (test each message independently).",
    )
    args = parser.parse_args()

    load_agent_env()
    active_model = (
        args.model
        or os.getenv("INTERPRETER_MODEL")
        or os.getenv("GEMINI_MODEL")
        or os.getenv("OPENAI_MODEL")
        or os.getenv("MODEL")
        or DEFAULT_GEMINI_MODEL
    )
    active_reasoning = args.reasoning_effort or os.getenv("INTERPRETER_REASONING_EFFORT", "low")
    active_base_url = (
        os.getenv("GEMINI_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("BASE_URL")
        or DEFAULT_GEMINI_BASE_URL
    )
    domain = DomainContext() if args.generic_domain else ALL_BEAUTY_DOMAIN

    print("=" * 72)
    print("INTERPRETER INTERACTIVE TESTER")
    print(f"Model    : {active_model} (reasoning_effort={active_reasoning})")
    print(f"Base URL : {active_base_url}")
    print(f"Domain   : {domain.domain_name}")
    print(f"History  : {'stateless (không lưu lượt cũ)' if args.stateless else 'tự lưu mỗi câu user (gõ /reset để xóa)'}")
    print("=" * 72)
    _print_help()

    agent = InterpreterAgent.from_env(
        default_domain=domain,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
    )

    chat_history: list[ChatMessage] = []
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

        if user_text == "/history":
            _show_history(chat_history)
            continue

        if user_text == "/compact":
            compact = not compact
            print(f"Chế độ compact: {'BẬT' if compact else 'TẮT'}\n")
            continue

        if user_text == "/reset":
            chat_history.clear()
            last_recommended_items.clear()
            print("Đã xóa chat_history và last_recommended_items.\n")
            continue

        if user_text.startswith("/items"):
            parts = user_text.split()[1:]
            if not parts:
                _show_items(last_recommended_items)
            elif len(parts) == 1 and parts[0].lower() == "clear":
                last_recommended_items.clear()
                print("Đã xóa last_recommended_items.\n")
            else:
                found = get_items_by_ids(parts)
                missing = [p for p in parts if p not in {i["item_id"] for i in found}]
                if found:
                    last_recommended_items = found
                    _show_items(last_recommended_items)
                if missing:
                    print(f"Không tìm thấy item_id trong MOCK_CATALOG: {missing}\n")
            continue

        print(
            f"[context] history={len(chat_history)} | "
            f"last_items={[it['item_id'] for it in last_recommended_items]}"
        )
        t0 = time.perf_counter()
        result = agent.interpret(
            user_text,
            chat_history=chat_history,
            last_recommended_items=last_recommended_items,
            domain_context=domain,
        )
        elapsed = time.perf_counter() - t0

        data = result.model_dump()
        if compact:
            data = _strip_empty(data)

        print(f"[Interpreter output | {elapsed:.2f}s | fallback={result.used_fallback}]")
        print(json.dumps(data, ensure_ascii=False, indent=2))
        print()

        if not args.stateless:
            chat_history.append(ChatMessage(role="user", content=user_text))


if __name__ == "__main__":
    main()
