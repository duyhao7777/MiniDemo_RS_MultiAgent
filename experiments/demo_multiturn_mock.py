"""Multi-turn simulator showing how Session State feeds Interpreter & Responder."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agents.interpreter import (
    ALL_BEAUTY_DOMAIN,
    InterpretedRequest,
    InterpreterAgent,
    make_interpreter_node,
)
from agents.responder import (
    DraftedResponse,
    ResponderAgent,
    make_responder_node,
)
from experiments.mock_conversations import MOCK_SCENARIOS, get_items_by_ids


class _SingleUseStructured:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def invoke(self, messages: Any) -> Any:
        return self._payload


class _ScriptedLLM:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def with_structured_output(self, schema: Any, method: str = "json_schema") -> Any:
        return _SingleUseStructured(self._payload)


def _mock_manager_live(state: dict[str, Any]) -> dict[str, Any]:
    """Simple keyword/price Manager for --live mode against MOCK_CATALOG."""
    from experiments.mock_conversations import MOCK_CATALOG

    req = state["interpreted_request"]
    intent = req["intent"]

    if intent == "feedback":
        sig = req.get("feedback_signal") or {}
        return {
            "feedback_summary": (
                f"sentiment={sig.get('sentiment')}, "
                f"liked={sig.get('liked_aspects', [])}, "
                f"disliked={sig.get('disliked_aspects', [])}"
            ),
            "recommended_items": [],
        }

    if intent in ("clarify", "chitchat", "out_of_scope"):
        return {"recommended_items": []}

    # Resolved item IDs take priority for compare / ask_detail
    resolved_ids = (req.get("references") or {}).get("resolved_item_ids") or []
    if resolved_ids and intent in ("compare", "ask_detail"):
        return {"recommended_items": get_items_by_ids(resolved_ids)}

    filters = req.get("filters") or {}
    max_price = filters.get("price_max")
    top_k = filters.get("top_k") or 3
    query_tokens = set((req.get("search_query") or "").lower().split())

    scored: list[tuple[int, dict[str, Any]]] = []
    for item in MOCK_CATALOG:
        if max_price is not None and item["price"] > max_price:
            continue
        blob = " ".join(
            [
                item["title"],
                item["category"],
                item.get("reason", ""),
                " ".join(item.get("evidence", [])),
            ]
        ).lower()
        overlap = sum(1 for tok in query_tokens if len(tok) > 2 and tok in blob)
        if overlap > 0 or not query_tokens:
            scored.append((overlap, item))

    scored.sort(key=lambda pair: (pair[0], pair[1].get("score", 0)), reverse=True)
    return {"recommended_items": [item for _, item in scored[:top_k]]}


def _short_items(items: list[dict[str, Any]]) -> list[str]:
    return [f"{it['item_id']} ({it['title']})" for it in items]


def run_scenario(scenario_key: str, *, live: bool = False) -> None:
    scenario = MOCK_SCENARIOS[scenario_key]
    print("=" * 80)
    print(scenario["title"])
    print(f"Mô tả: {scenario['description']}")
    print("=" * 80)

    # Simulated Session Memory maintained by Backend / UI / LangGraph Checkpointer
    chat_history: list[dict[str, str]] = []
    last_recommended_items: list[dict[str, Any]] = []

    live_interpreter = InterpreterAgent.from_env(default_domain=ALL_BEAUTY_DOMAIN) if live else None
    live_responder = ResponderAgent.from_env() if live else None

    for idx, turn in enumerate(scenario["turns"], start=1):
        user_text = turn["user_message"]
        print(f"\n--- LƯỢT {idx} ---")
        print(f"[USER chỉ gõ text]: {user_text}")
        print(
            "[SESSION STATE bơm vào Interpreter]: "
            f"chat_history={len(chat_history)} tin nhắn, "
            f"last_recommended_items={_short_items(last_recommended_items)}"
        )

        # Build state exactly as Backend/App would before invoking the graph
        state: dict[str, Any] = {
            "user_message": user_text,
            "user_id": scenario["user_id"],
            "chat_history": list(chat_history),
            "last_recommended_items": list(last_recommended_items),
        }

        if live:
            assert live_interpreter is not None and live_responder is not None
            state.update(make_interpreter_node(live_interpreter)(state))
            state.update(_mock_manager_live(state))
            state.update(make_responder_node(live_responder)(state))
        else:
            mock_req_data = dict(turn["mock_interpreted"])
            mock_req_data["raw_query"] = user_text
            mock_interp = InterpreterAgent(
                llm=_ScriptedLLM(InterpretedRequest.model_validate(mock_req_data)),  # type: ignore[arg-type]
                default_domain=ALL_BEAUTY_DOMAIN,
            )
            state.update(make_interpreter_node(mock_interp)(state))

            # Simulate Manager routing & returning items/notes
            state["recommended_items"] = get_items_by_ids(turn.get("manager_item_ids", []))
            for k, v in (turn.get("manager_notes") or {}).items():
                state[k] = v

            mock_resp_payload = turn.get("mock_response")
            mock_resp = ResponderAgent(
                llm=_ScriptedLLM(
                    DraftedResponse.model_validate(mock_resp_payload)
                    if mock_resp_payload is not None
                    else DraftedResponse(message="")
                )  # type: ignore[arg-type]
            )
            state.update(make_responder_node(mock_resp)(state))

        interpreted = state["interpreted_request"]
        compact_interp = {
            "intent": interpreted["intent"],
            "language": interpreted["language"],
            "search_query": interpreted["search_query"],
            "filters": {k: v for k, v in (interpreted.get("filters") or {}).items() if v not in (None, [], {})},
            "references": interpreted.get("references"),
            "feedback_signal": interpreted.get("feedback_signal"),
            "routing_hints": interpreted.get("routing_hints"),
            "needs_clarification": interpreted.get("needs_clarification"),
        }
        compact_interp = {k: v for k, v in compact_interp.items() if v not in (None, [], {})}
        print("[INTERPRETER OUTPUT]:")
        print(json.dumps(compact_interp, ensure_ascii=False, indent=2))

        resp = state["response"]
        print(
            f"[MANAGER -> RESPONDER] mode={resp['mode']}, "
            f"items_in={len(state['recommended_items'])}, "
            f"grounding_verified={resp['grounding_verified']}"
        )
        print("[RESPONDER MESSAGE]:")
        print(state["final_answer"])

        # Backend updates Session Memory AFTER turn completes for the NEXT turn!
        chat_history.append({"role": "user", "content": user_text})
        chat_history.append({"role": "assistant", "content": state["final_answer"]})
        if resp.get("display_items"):
            last_recommended_items = resp["display_items"]

        print(
            "[SESSION STATE lưu lại cho lượt sau]: "
            f"chat_history={len(chat_history)} tin nhắn, "
            f"last_recommended_items={_short_items(last_recommended_items)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-turn MAS-RS mock conversation demos.")
    parser.add_argument(
        "--scenario",
        choices=list(MOCK_SCENARIOS.keys()),
        help="Run a single scenario.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all scenarios.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available scenarios.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Call real Gemini API from .env instead of scripted mock responses.",
    )
    args = parser.parse_args()

    if args.list:
        for key, data in MOCK_SCENARIOS.items():
            print(f"- {key}: {data['title']} ({len(data['turns'])} lượt)")
        return

    keys = list(MOCK_SCENARIOS.keys()) if args.all else [args.scenario or "multiturn_skincare"]
    for key in keys:
        run_scenario(key, live=bool(args.live))


if __name__ == "__main__":
    main()
