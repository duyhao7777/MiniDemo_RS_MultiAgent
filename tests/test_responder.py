"""Unit tests for the Responder agent and its LangGraph node."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from agents.responder import (
    DraftedResponse,
    RecommendedItem,
    ResponderAgent,
    ResponderInput,
    determine_mode,
    make_responder_node,
    verify_grounding,
)


class FakeStructuredLLM:
    def __init__(self, result: Any = None, exc: Exception | None = None) -> None:
        self._result = result
        self._exc = exc
        self.calls: list[Any] = []

    def invoke(self, messages: Any) -> Any:
        self.calls.append(messages)
        if self._exc is not None:
            raise self._exc
        return self._result


class FakeLLM:
    def __init__(
        self,
        *,
        structured_result: Any = None,
        structured_exc: Exception | None = None,
        raw_content: Any = None,
        raw_exc: Exception | None = None,
    ) -> None:
        self.structured_runnable = FakeStructuredLLM(structured_result, structured_exc)
        self.raw_content = raw_content
        self.raw_exc = raw_exc
        self.raw_calls: list[Any] = []

    def with_structured_output(self, schema: Any, method: str = "json_schema") -> FakeStructuredLLM:
        return self.structured_runnable

    def invoke(self, messages: Any) -> Any:
        self.raw_calls.append(messages)
        if self.raw_exc is not None:
            raise self.raw_exc
        return SimpleNamespace(content=self.raw_content)


def _sample_items() -> list[RecommendedItem]:
    return [
        RecommendedItem(
            item_id="ITEM_1",
            title="CalmGlow Gel Moisturizer",
            brand="CalmGlow",
            price=18.5,
            currency="USD",
            rating=4.6,
            review_count=320,
            reason="Oil-free and fragrance-free.",
        ),
        RecommendedItem(
            item_id="ITEM_2",
            title="PureDew Barrier Lotion",
            brand="PureDew",
            price=22.0,
            currency="USD",
            rating=4.4,
            review_count=180,
            reason="Lightweight niacinamide formula.",
        ),
    ]


def test_error_mode_uses_deterministic_message_without_llm() -> None:
    llm = FakeLLM(structured_exc=RuntimeError("Should not be called"))
    agent = ResponderAgent(llm=llm)  # type: ignore[arg-type]

    out = agent.run(
        ResponderInput(
            user_query="Tìm kem dưỡng ẩm",
            language="vi",
            error_message="Database connection failed",
        )
    )

    assert out.mode == "error"
    assert "Database connection failed" not in out.message  # Never leak internal error
    assert out.fallback_reason == "Database connection failed"
    assert llm.structured_runnable.calls == []


def test_clarification_mode_formats_questions_without_llm() -> None:
    llm = FakeLLM(structured_exc=RuntimeError("Should not be called"))
    agent = ResponderAgent(llm=llm)  # type: ignore[arg-type]

    out = agent.run(
        ResponderInput(
            user_query="Suggest something",
            intent="clarify",
            language="en",
            clarifying_questions=[
                "What category are you interested in?",
                "What is your budget?",
            ],
        )
    )

    assert out.mode == "clarification"
    assert "What category are you interested in?" in out.message
    assert "What is your budget?" in out.message
    assert llm.structured_runnable.calls == []


def test_no_results_mode_gives_helpful_suggestions() -> None:
    llm = FakeLLM(structured_exc=RuntimeError("Should not be called"))
    agent = ResponderAgent(llm=llm)  # type: ignore[arg-type]

    out = agent.run(
        ResponderInput(
            user_query="Tìm kem dưỡng dưới 1 USD",
            intent="recommend",
            language="vi",
            recommended_items=[],
        )
    )

    assert out.mode == "no_results"
    assert len(out.suggested_followups) > 0
    assert llm.structured_runnable.calls == []


def test_grounding_verification_flags_hallucinated_ids() -> None:
    draft = DraftedResponse(
        message="Mình gợi ý ITEM_1 và ITEM_FAKE.",
        referenced_item_ids=["ITEM_1", "ITEM_FAKE"],
        suggested_followups=["So sánh thêm"],
    )
    llm = FakeLLM(structured_result=draft)
    agent = ResponderAgent(llm=llm)  # type: ignore[arg-type]

    out = agent.run(
        ResponderInput(
            user_query="Gợi ý kem dưỡng",
            intent="recommend",
            language="vi",
            recommended_items=_sample_items(),
        )
    )

    assert out.mode == "recommendation"
    assert out.grounding_verified is False
    assert out.ungrounded_item_ids == ["ITEM_FAKE"]
    assert out.referenced_item_ids == ["ITEM_1"]
    assert [item.item_id for item in out.display_items] == ["ITEM_1"]


def test_recommendation_llm_failure_uses_grounded_markdown_fallback() -> None:
    llm = FakeLLM(
        structured_exc=RuntimeError("timeout"),
        raw_exc=RuntimeError("endpoint down"),
    )
    agent = ResponderAgent(llm=llm)  # type: ignore[arg-type]

    out = agent.run(
        ResponderInput(
            user_query="Gợi ý kem dưỡng",
            intent="recommend",
            language="vi",
            recommended_items=_sample_items(),
        )
    )

    assert out.used_fallback is True
    assert out.grounding_verified is True
    assert "CalmGlow Gel Moisturizer" in out.message
    assert "18.50 USD" in out.message
    assert "PureDew Barrier Lotion" in out.message
    assert out.referenced_item_ids == ["ITEM_1", "ITEM_2"]


def test_raw_plain_text_fallback_extracts_mentioned_items() -> None:
    llm = FakeLLM(
        structured_exc=ValueError("structured unsupported"),
        raw_content="I recommend CalmGlow Gel Moisturizer for oily skin.",
    )
    agent = ResponderAgent(llm=llm)  # type: ignore[arg-type]

    out = agent.run(
        ResponderInput(
            user_query="Recommend moisturizer",
            intent="recommend",
            language="en",
            recommended_items=_sample_items(),
        )
    )

    assert out.used_fallback is False
    assert out.grounding_verified is True
    assert out.referenced_item_ids == ["ITEM_1"]
    assert [i.item_id for i in out.display_items] == ["ITEM_1"]


def test_langgraph_node_normalizes_loose_items_and_state() -> None:
    draft = DraftedResponse(
        message="So sánh ITEM_1 và ITEM_2...",
        referenced_item_ids=["ITEM_1", "ITEM_2"],
        suggested_followups=["Chọn cái nào rẻ hơn?"],
    )
    llm = FakeLLM(structured_result=draft)
    agent = ResponderAgent(llm=llm)  # type: ignore[arg-type]
    node = make_responder_node(agent)

    state = {
        "interpreted_request": {
            "raw_query": "So sánh 2 sản phẩm này",
            "intent": "compare",
            "language": "vi",
        },
        "recommended_items": [
            {"id": "ITEM_1", "name": "CalmGlow", "price": 18.5},
            {"id": "ITEM_2", "name": "PureDew", "price": 22.0},
        ],
        "reflection_notes": "Highlight price difference clearly.",
    }

    update = node(state)

    assert update["final_answer"] == "So sánh ITEM_1 và ITEM_2..."
    assert update["response"]["mode"] == "comparison"
    assert update["response"]["grounding_verified"] is True
    assert len(update["response"]["display_items"]) == 2


def test_transient_503_skips_raw_retry() -> None:
    llm = FakeLLM(
        structured_exc=RuntimeError("Error code: 503 - Service Unavailable"),
        raw_content="Should not be reached",
    )
    agent = ResponderAgent(llm=llm)  # type: ignore[arg-type]

    out = agent.run(
        ResponderInput(
            user_query="Gợi ý kem dưỡng",
            intent="recommend",
            language="vi",
            recommended_items=_sample_items(),
        )
    )

    assert out.used_fallback is True
    assert out.grounding_verified is True
    assert "503" in (out.fallback_reason or "")
    assert llm.raw_calls == []


def test_determine_mode_priority_rules() -> None:
    assert determine_mode(ResponderInput(user_query="x", error_message="boom")) == "error"
    assert determine_mode(ResponderInput(user_query="x", intent="clarify")) == "clarification"
    assert determine_mode(ResponderInput(user_query="x", intent="feedback")) == "feedback_ack"
    assert determine_mode(ResponderInput(user_query="x", intent="chitchat")) == "chitchat"
    assert determine_mode(ResponderInput(user_query="x", intent="out_of_scope")) == "out_of_scope"
    assert determine_mode(ResponderInput(user_query="x", intent="recommend")) == "no_results"
    assert (
        determine_mode(
            ResponderInput(
                user_query="x",
                intent="compare",
                recommended_items=_sample_items(),
            )
        )
        == "comparison"
    )
    assert (
        determine_mode(
            ResponderInput(
                user_query="x",
                intent="ask_detail",
                recommended_items=_sample_items(),
            )
        )
        == "detail"
    )


def test_verify_grounding_backfills_display_items_and_followups() -> None:
    items = _sample_items()
    inp = ResponderInput(
        user_query="Gợi ý kem dưỡng",
        intent="recommend",
        language="vi",
        recommended_items=items,
    )
    draft = DraftedResponse(
        message="Mình gợi ý các sản phẩm phù hợp bên dưới.",
        referenced_item_ids=[],
        suggested_followups=[],
    )

    out = verify_grounding(draft, inp, "recommendation")

    assert out.grounding_verified is True
    assert [i.item_id for i in out.display_items] == ["ITEM_1", "ITEM_2"]
    assert len(out.suggested_followups) > 0
