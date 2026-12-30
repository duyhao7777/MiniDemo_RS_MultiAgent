"""Unit tests for the Interpreter agent and its LangGraph node."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from agents.interpreter import (
    ALL_BEAUTY_DOMAIN,
    ChatMessage,
    InterpretedRequest,
    InterpreterAgent,
    QueryFilters,
    ReferenceResolution,
    detect_language,
    make_interpreter_node,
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


def test_detect_language_vi_and_en() -> None:
    assert detect_language("Tìm kem dưỡng ẩm cho da dầu") == "vi"
    assert detect_language("goi y san pham gia re") == "vi"
    assert detect_language("Recommend a fragrance-free moisturizer") == "en"


def test_empty_input_short_circuits_without_llm() -> None:
    llm = FakeLLM(structured_exc=RuntimeError("Should not be called"))
    agent = InterpreterAgent(llm=llm)  # type: ignore[arg-type]

    result = agent.interpret("   ")

    assert result.intent == "clarify"
    assert result.needs_clarification is True
    assert len(result.clarifying_questions) == 1
    assert result.used_fallback is False
    assert llm.structured_runnable.calls == []


def test_recommend_sanitizes_filters_and_defaults() -> None:
    raw = InterpretedRequest(
        raw_query="ignored",
        intent="recommend",
        language="vi",
        search_query="",
        rewritten_query="",
        filters=QueryFilters(
            price_min=50.0,
            price_max=20.0,
            min_rating=7.5,
            top_k=99,
            include_features=["Oily Skin", "oily skin", " lightweight "],
            exclude_features=["fragrance", "Fragrance"],
        ),
        confidence=1.8,
        routing_hints=[],
    )
    llm = FakeLLM(structured_result=raw)
    agent = InterpreterAgent(llm=llm, default_domain=ALL_BEAUTY_DOMAIN)  # type: ignore[arg-type]

    result = agent.interpret("Tìm kem dưỡng da dầu dưới 50 USD")

    assert result.raw_query == "Tìm kem dưỡng da dầu dưới 50 USD"
    assert result.search_query == "Tìm kem dưỡng da dầu dưới 50 USD"
    assert result.rewritten_query == "Tìm kem dưỡng da dầu dưới 50 USD"
    assert result.filters.price_min == 20.0
    assert result.filters.price_max == 50.0
    assert result.filters.currency == ALL_BEAUTY_DOMAIN.default_currency
    assert result.filters.min_rating == 5.0
    assert result.filters.top_k == ALL_BEAUTY_DOMAIN.max_top_k
    assert result.filters.include_features == ["Oily Skin", "lightweight"]
    assert result.filters.exclude_features == ["fragrance"]
    assert result.confidence == 1.0
    assert result.routing_hints == ["user_agent", "item_agent"]


def test_feedback_intent_ensures_feedback_signal() -> None:
    raw = InterpretedRequest(
        raw_query="Cái này mùi nồng quá",
        intent="feedback",
        language="vi",
        search_query="",
        rewritten_query="Không thích sản phẩm đầu tiên vì mùi nồng",
        references=ReferenceResolution(is_followup=True, resolved_item_ids=["ITEM_1"]),
        feedback_signal=None,
    )
    llm = FakeLLM(structured_result=raw)
    agent = InterpreterAgent(llm=llm)  # type: ignore[arg-type]

    result = agent.interpret(
        "Cái này mùi nồng quá",
        last_recommended_items=[{"item_id": "ITEM_1", "title": "Perfumed Lotion"}],
    )

    assert result.feedback_signal is not None
    assert result.feedback_signal.target_item_ids == ["ITEM_1"]
    assert "feedback_agent" in result.routing_hints


def test_structured_output_failure_falls_back_to_json_fence_parse() -> None:
    payload = {
        "raw_query": "Show me gentle cleansers",
        "intent": "recommend",
        "language": "en",
        "search_query": "gentle facial cleanser",
        "rewritten_query": "Show me gentle facial cleansers",
        "filters": {"category": "Skin Care", "top_k": 3},
        "routing_hints": ["item_agent"],
        "confidence": 0.9,
    }
    raw_text = f"Sure, here is the JSON:\n```json\n{json.dumps(payload)}\n```"
    llm = FakeLLM(
        structured_exc=ValueError("json_schema unsupported"),
        raw_content=raw_text,
    )
    agent = InterpreterAgent(llm=llm)  # type: ignore[arg-type]

    result = agent.interpret("Show me gentle cleansers")

    assert result.used_fallback is False
    assert result.intent == "recommend"
    assert result.search_query == "gentle facial cleanser"
    assert result.filters.top_k == 3
    assert len(llm.raw_calls) == 1


def test_total_llm_failure_returns_safe_fallback() -> None:
    llm = FakeLLM(
        structured_exc=RuntimeError("timeout"),
        raw_exc=RuntimeError("network down"),
    )
    agent = InterpreterAgent(llm=llm)  # type: ignore[arg-type]

    result = agent.interpret("Tìm son dưỡng môi không màu")

    assert result.used_fallback is True
    assert result.intent == "recommend"
    assert result.language == "vi"
    assert result.search_query == "Tìm son dưỡng môi không màu"
    assert "RuntimeError" in (result.fallback_reason or "")
    assert result.routing_hints == ["user_agent", "item_agent"]


def test_langgraph_node_extracts_messages_and_outputs_dict() -> None:
    raw = InterpretedRequest(
        raw_query="Cái thứ 2 có rẻ hơn không?",
        intent="ask_detail",
        language="vi",
        search_query="PureDew Niacinamide Barrier Lotion price",
        rewritten_query="Hỏi giá sản phẩm PureDew Niacinamide Barrier Lotion",
        references=ReferenceResolution(is_followup=True, resolved_item_ids=["B002"]),
        routing_hints=["item_agent"],
    )
    llm = FakeLLM(structured_result=raw)
    agent = InterpreterAgent(llm=llm)  # type: ignore[arg-type]
    node = make_interpreter_node(agent)

    state = {
        "messages": [
            {"role": "user", "content": "Tìm kem dưỡng ẩm"},
            {"role": "assistant", "content": "Mình gợi ý B001 và B002."},
            {"role": "user", "content": "Cái thứ 2 có rẻ hơn không?"},
        ],
        "last_recommended_items": [
            {"item_id": "B001", "title": "CalmGlow"},
            {"item_id": "B002", "title": "PureDew"},
        ],
    }

    update = node(state)

    assert "interpreted_request" in update
    interpreted = update["interpreted_request"]
    assert interpreted["intent"] == "ask_detail"
    assert interpreted["references"]["resolved_item_ids"] == ["B002"]

    sent_payload_text = llm.structured_runnable.calls[0][1].content
    assert "Tìm kem dưỡng ẩm" in sent_payload_text
    assert "B002" in sent_payload_text


def test_history_window_truncates_old_messages() -> None:
    raw = InterpretedRequest(
        raw_query="test",
        intent="recommend",
        language="en",
        search_query="test",
        rewritten_query="test",
    )
    llm = FakeLLM(structured_result=raw)
    agent = InterpreterAgent(llm=llm, history_window=2)  # type: ignore[arg-type]

    history = [
        ChatMessage(role="user", content="OLD_MESSAGE_SHOULD_DROP"),
        ChatMessage(role="assistant", content="OLD_REPLY_SHOULD_DROP"),
        ChatMessage(role="user", content="RECENT_USER"),
        ChatMessage(role="assistant", content="RECENT_ASSISTANT"),
    ]
    agent.interpret("new turn", chat_history=history)

    prompt_text = llm.structured_runnable.calls[0][1].content
    assert "OLD_MESSAGE_SHOULD_DROP" not in prompt_text
    assert "RECENT_USER" in prompt_text
    assert "RECENT_ASSISTANT" in prompt_text


def test_stray_single_char_with_history_short_circuits_to_clarify() -> None:
    llm = FakeLLM(structured_exc=RuntimeError("Should not be called"))
    agent = InterpreterAgent(llm=llm)  # type: ignore[arg-type]

    result = agent.interpret(
        "c",
        chat_history=[ChatMessage(role="user", content="có loại dầu gội nào tốt không")],
    )

    assert result.intent == "clarify"
    assert result.language == "vi"
    assert result.search_query == ""
    assert result.needs_clarification is True
    assert result.used_fallback is False
    assert llm.structured_runnable.calls == []


def test_punctuation_and_repeated_char_noise_short_circuit_to_clarify() -> None:
    llm = FakeLLM(structured_exc=RuntimeError("Should not be called"))
    agent = InterpreterAgent(llm=llm)  # type: ignore[arg-type]

    for noisy in ("...", "???", "aaaa", "zzzzz"):
        result = agent.interpret(noisy)
        assert result.intent == "clarify"
        assert result.needs_clarification is True
        assert result.search_query == ""

    assert llm.structured_runnable.calls == []


def test_numeric_index_rule_checks_last_recommended_items() -> None:
    llm_fail = FakeLLM(structured_exc=RuntimeError("Should not be called"))
    agent_no_items = InterpreterAgent(llm=llm_fail)  # type: ignore[arg-type]
    blocked = agent_no_items.interpret("2")
    assert blocked.intent == "clarify"
    assert llm_fail.structured_runnable.calls == []

    resolved = InterpretedRequest(
        raw_query="2",
        intent="ask_detail",
        language="vi",
        search_query="PureDew Lotion",
        rewritten_query="Xem chi tiết sản phẩm số 2",
        references=ReferenceResolution(is_followup=True, resolved_item_ids=["B002"]),
    )
    llm_ok = FakeLLM(structured_result=resolved)
    agent_with_items = InterpreterAgent(llm=llm_ok)  # type: ignore[arg-type]
    allowed = agent_with_items.interpret(
        "2",
        last_recommended_items=[
            {"item_id": "B001", "title": "CalmGlow"},
            {"item_id": "B002", "title": "PureDew"},
        ],
    )
    assert allowed.intent == "ask_detail"
    assert len(llm_ok.structured_runnable.calls) == 1


def test_allowed_short_reply_passes_through_to_llm() -> None:
    raw = InterpretedRequest(
        raw_query="ok",
        intent="chitchat",
        language="en",
        search_query="",
        rewritten_query="ok",
    )
    llm = FakeLLM(structured_result=raw)
    agent = InterpreterAgent(llm=llm)  # type: ignore[arg-type]

    result = agent.interpret("ok")

    assert result.intent == "chitchat"
    assert len(llm.structured_runnable.calls) == 1


def test_exact_chitchat_short_circuits_without_llm() -> None:
    llm = FakeLLM(structured_exc=RuntimeError("Should not be called"))
    agent = InterpreterAgent(llm=llm)  # type: ignore[arg-type]

    for msg in ("Chào bạn!", "cảm ơn", "hello", "bye..."):
        result = agent.interpret(msg)
        assert result.intent == "chitchat"
        assert result.search_query == ""
        assert result.used_fallback is False

    assert llm.structured_runnable.calls == []


def test_greeting_with_product_request_still_uses_llm() -> None:
    raw = InterpretedRequest(
        raw_query="Chào bạn, tìm sữa rửa mặt cho da dầu",
        intent="recommend",
        language="vi",
        search_query="sữa rửa mặt cho da dầu",
        rewritten_query="Tìm sữa rửa mặt cho da dầu",
    )
    llm = FakeLLM(structured_result=raw)
    agent = InterpreterAgent(llm=llm)  # type: ignore[arg-type]

    result = agent.interpret("Chào bạn, tìm sữa rửa mặt cho da dầu")

    assert result.intent == "recommend"
    assert len(llm.structured_runnable.calls) == 1


def test_transient_503_skips_raw_json_retry() -> None:
    llm = FakeLLM(
        structured_exc=RuntimeError("Error code: 503 - Service Unavailable"),
        raw_content='{"intent": "recommend"}',
    )
    agent = InterpreterAgent(llm=llm)  # type: ignore[arg-type]

    result = agent.interpret("Tìm kem dưỡng ẩm cho da dầu")

    assert result.used_fallback is True
    assert "503" in (result.fallback_reason or "")
    assert llm.raw_calls == []
