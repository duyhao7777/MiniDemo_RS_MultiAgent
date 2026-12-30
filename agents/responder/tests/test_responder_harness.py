"""Agent Harness tests for Responder (grounding reflection, tracing, ItemAgent compatibility)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agents.responder import (
    Config,
    DraftedResponse,
    RecommendedItem,
    ResponderAgent,
    TerminationReason,
    make_responder_node,
)


class ScriptedStructured:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[Any] = []

    def invoke(self, messages: Any) -> Any:
        self.calls.append(messages)
        item = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        if isinstance(item, Exception):
            raise item
        return item


class ScriptedModel:
    def __init__(self, responses: list[Any]) -> None:
        self.runnable = ScriptedStructured(responses)

    def with_structured_output(self, schema: Any, method: str = "json_schema") -> Any:
        return self.runnable


def _items() -> list[dict[str, Any]]:
    return [
        {
            "item_id": "P001",
            "title": "Dầu gội Bạch Mai Quả Bơ & Dừa – 650ml",
            "brand": "Bạch Mai",
            "category": "Hair Care",
            "price": 195000,
            "currency": "VND",
            "rating": 4.7,
        },
        {
            "item_id": "P003",
            "title": "Dầu gội Bạch Mai Oải Hương & Gỗ Thông – 650ml",
            "brand": "Bạch Mai",
            "category": "Hair Care",
            "price": 220000,
            "currency": "VND",
            "rating": 4.9,
        },
    ]


def test_reflection_repairs_hallucinated_item_id(tmp_path: Path) -> None:
    bad = DraftedResponse(
        message="Gợi ý P001 và P999.",
        referenced_item_ids=["P001", "P999"],
        suggested_followups=["So sánh"],
    )
    good = DraftedResponse(
        message="Gợi ý P001 và P003.",
        referenced_item_ids=["P001", "P003"],
        suggested_followups=["So sánh P001 và P003"],
    )
    model = ScriptedModel([bad, good])
    cfg = Config(runs_dir=tmp_path / ".runs", enable_trace=True)
    agent = ResponderAgent(llm=model, config=cfg)

    res = agent.respond_with_trace(
        user_query="Tìm dầu gội cho tóc dầu",
        intent="recommend",
        language="vi",
        recommended_items=_items(),
    )

    assert res.run.reason == TerminationReason.COMPLETED
    assert res.run.steps == 2
    assert res.run.verify_failures == 1
    assert res.output.grounding_verified is True
    assert res.output.referenced_item_ids == ["P001", "P003"]
    assert "<completion_check passed=\"false\">" in model.runnable.calls[1][-1].content

    trace_lines = [
        json.loads(line)
        for line in Path(res.run.trace_path).read_text(encoding="utf-8").splitlines()
    ]
    checks = [e for e in trace_lines if e["event"] == "completion_check"]
    assert [c["passed"] for c in checks] == [False, True]


def test_node_maps_cuong_item_agent_fields(tmp_path: Path) -> None:
    draft = DraftedResponse(
        message="Mình gợi ý Dầu gội Bạch Mai P001 (195,000 VND).",
        referenced_item_ids=["P001"],
        suggested_followups=["Xem thêm dầu gội khác"],
    )
    cfg = Config(runs_dir=tmp_path / ".runs", enable_trace=False)
    agent = ResponderAgent(llm=ScriptedModel([draft]), config=cfg)
    node = make_responder_node(agent)

    # Exact shape returned by Cuong's ItemAgent SimilarItem (product_id, price_vnd, similarity, sub_category)
    state = {
        "interpreted_request": {
            "raw_query": "Tìm dầu gội cho tóc dầu",
            "intent": "recommend",
            "language": "vi",
        },
        "recommended_items": [
            {
                "product_id": "P001",
                "title": "Dầu gội Bạch Mai Quả Bơ & Dừa – 650ml",
                "category": "Hair Care",
                "sub_category": "Dầu gội",
                "brand": "Bạch Mai",
                "price_vnd": 195000,
                "rating": 4.7,
                "similarity": 0.5053,
            }
        ],
    }

    update = node(state)
    item = update["response"]["display_items"][0]
    assert item["item_id"] == "P001"
    assert item["price"] == 195000
    assert item["currency"] == "VND"
    assert item["score"] == 0.5053
    assert item["attributes"]["sub_category"] == "Dầu gội"
    assert update["responder_run"]["reason"] == "completed"


def test_schema_forbids_extra_fields() -> None:
    try:
        RecommendedItem(
            item_id="P001",
            title="Test",
            unexpected_field="boom",  # type: ignore[call-arg]
        )
    except ValidationError:
        return
    raise AssertionError("Expected ValidationError for extra field")
