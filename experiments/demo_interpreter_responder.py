"""CLI demo running Interpreter -> Mock Manager -> Responder end-to-end."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when executed directly as a script
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agents.interpreter import (
    ALL_BEAUTY_DOMAIN,
    InterpretedRequest,
    InterpreterAgent,
    QueryFilters,
    make_interpreter_node,
)
from agents.responder import (
    DraftedResponse,
    ResponderAgent,
    make_responder_node,
)

MOCK_CATALOG = [
    {
        "item_id": "B001SKIN01",
        "title": "Kem dưỡng ẩm dạng gel không mùi CalmGlow",
        "brand": "CalmGlow",
        "category": "Chăm sóc da",
        "price": 18.5,
        "currency": "USD",
        "rating": 4.6,
        "review_count": 324,
        "score": 0.94,
        "reason": "Kết cấu gel không dầu, không mùi và nằm trong ngân sách 25 USD.",
        "evidence": ["không mùi", "da dầu", "dạng gel"],
        "attributes": {"loai_da": "da dầu", "khong_mui": True, "dung_tich": "50ml"},
    },
    {
        "item_id": "B002SKIN02",
        "title": "Sữa dưỡng phục hồi hàng rào da Niacinamide PureDew",
        "brand": "PureDew",
        "category": "Chăm sóc da",
        "price": 22.0,
        "currency": "USD",
        "rating": 4.4,
        "review_count": 187,
        "score": 0.89,
        "reason": "Kết cấu nhẹ, chứa niacinamide hỗ trợ hàng rào da và không gây nặng mặt.",
        "evidence": ["niacinamide", "kết cấu nhẹ", "phục hồi da"],
        "attributes": {"loai_da": "da dầu / hỗn hợp", "khong_mui": False, "dung_tich": "75ml"},
    },
]


class _MockStructuredRunnable:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def invoke(self, messages: Any) -> Any:
        return self._payload


class _MockInterpreterLLM:
    def with_structured_output(self, schema: Any, method: str = "json_schema") -> Any:
        return _MockStructuredRunnable(
            InterpretedRequest(
                raw_query="",
                intent="recommend",
                language="vi",
                search_query="kem dưỡng ẩm không mùi cho da dầu",
                rewritten_query="Tìm kem dưỡng ẩm không mùi cho da dầu dưới 25 USD",
                filters=QueryFilters(
                    category="Chăm sóc da",
                    price_max=25.0,
                    currency="USD",
                    include_features=["dưỡng ẩm", "da dầu"],
                    exclude_features=["mùi hương"],
                    top_k=2,
                ),
                routing_hints=["user_agent", "item_agent"],
                confidence=0.95,
                reasoning_summary="Người dùng cần kem dưỡng ẩm không mùi cho da dầu dưới 25 USD.",
            )
        )


class _MockResponderLLM:
    def with_structured_output(self, schema: Any, method: str = "json_schema") -> Any:
        return _MockStructuredRunnable(
            DraftedResponse(
                message=(
                    "Dưới đây là 2 kem dưỡng ẩm phù hợp cho da dầu dưới 25 USD:\n\n"
                    "1. **Kem dưỡng ẩm dạng gel không mùi CalmGlow** (CalmGlow — 18.50 USD, 4.6/5, 324 reviews)\n"
                    "   - Kết cấu gel không dầu, không mùi và nằm gọn trong ngân sách 25 USD của bạn.\n"
                    "2. **Sữa dưỡng phục hồi hàng rào da Niacinamide PureDew** (PureDew — 22 USD, 4.4/5, 187 reviews)\n"
                    "   - Kết cấu nhẹ, có niacinamide hỗ trợ hàng rào da và không gây nặng mặt."
                ),
                referenced_item_ids=["B001SKIN01", "B002SKIN02"],
                suggested_followups=[
                    "So sánh 2 sản phẩm này giúp mình",
                    "Tìm thêm lựa chọn có giá dưới 15 USD",
                ],
            )
        )


def mock_manager(state: dict[str, Any]) -> dict[str, Any]:
    """Tiny placeholder simulating Manager routing to Item/Feedback agents."""
    interpreted = state["interpreted_request"]
    intent = interpreted["intent"]

    if intent == "feedback":
        signal = interpreted.get("feedback_signal") or {}
        return {
            "feedback_summary": (
                f"Sentiment={signal.get('sentiment')}, "
                f"disliked={signal.get('disliked_aspects', [])}, "
                f"liked={signal.get('liked_aspects', [])}"
            ),
            "recommended_items": [],
        }

    if intent in ("recommend", "compare", "ask_detail"):
        max_price = (interpreted.get("filters") or {}).get("price_max")
        items = [
            item
            for item in MOCK_CATALOG
            if max_price is None or item["price"] <= max_price
        ]
        return {"recommended_items": items}

    return {"recommended_items": []}


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo Interpreter -> Mock Manager -> Responder")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--mock", action="store_true", help="Run with mock LLMs (no API key needed).")
    mode_group.add_argument("--live", action="store_true", help="Run with real Gemini API from .env.")
    parser.add_argument(
        "--query",
        default="Tìm cho mình kem dưỡng ẩm cho da dầu không mùi dưới 25 USD",
        help="User query to test.",
    )
    args = parser.parse_args()

    use_live = bool(args.live)

    if use_live:
        interpreter = InterpreterAgent.from_env(default_domain=ALL_BEAUTY_DOMAIN)
        responder = ResponderAgent.from_env()
    else:
        interpreter = InterpreterAgent(
            llm=_MockInterpreterLLM(),  # type: ignore[arg-type]
            default_domain=ALL_BEAUTY_DOMAIN,
        )
        responder = ResponderAgent(llm=_MockResponderLLM())  # type: ignore[arg-type]

    interpreter_node = make_interpreter_node(interpreter)
    responder_node = make_responder_node(responder)

    state: dict[str, Any] = {
        "user_message": args.query,
        "user_id": "demo_user_01",
        "chat_history": [],
        "last_recommended_items": [],
    }
    state.update(interpreter_node(state))
    state.update(mock_manager(state))
    state.update(responder_node(state))

    print("=== 1. INTERPRETED REQUEST ===")
    print(json.dumps(state["interpreted_request"], ensure_ascii=False, indent=2))
    print("\n=== 2. FINAL RESPONSE ===")
    print(state["final_answer"])
    print("\n=== 3. RESPONSE METADATA ===")
    print(
        json.dumps(
            {
                "mode": state["response"]["mode"],
                "language": state["response"]["language"],
                "referenced_item_ids": state["response"]["referenced_item_ids"],
                "grounding_verified": state["response"]["grounding_verified"],
                "suggested_followups": state["response"]["suggested_followups"],
                "used_fallback": state["response"]["used_fallback"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
