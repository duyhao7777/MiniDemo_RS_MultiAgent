"""Agent Harness tests for Interpreter (reflection loop, tracing, extra='forbid', catalog sync)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agents.interpreter import (
    ALL_BEAUTY_DOMAIN,
    Config,
    InterpretedRequest,
    InterpreterAgent,
    ReferenceResolution,
    TerminationReason,
    make_interpreter_node,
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


def test_reflection_repairs_invalid_reference_id(tmp_path: Path) -> None:
    bad = InterpretedRequest(
        raw_query="Cái đầu tiên",
        intent="ask_detail",
        language="vi",
        search_query="P999",
        rewritten_query="Xem P999",
        references=ReferenceResolution(is_followup=True, resolved_item_ids=["P999"]),
    )
    good = InterpretedRequest(
        raw_query="Cái đầu tiên",
        intent="ask_detail",
        language="vi",
        search_query="Dầu gội Bạch Mai P001",
        rewritten_query="Xem P001",
        references=ReferenceResolution(is_followup=True, resolved_item_ids=["P001"]),
    )
    model = ScriptedModel([bad, good])
    cfg = Config(runs_dir=tmp_path / ".runs", enable_trace=True)
    agent = InterpreterAgent(llm=model, config=cfg, default_domain=ALL_BEAUTY_DOMAIN)

    res = agent.interpret_with_trace(
        "Cái đầu tiên",
        last_recommended_items=[{"product_id": "P001", "title": "Dầu gội Bạch Mai"}],
    )

    assert res.run.reason == TerminationReason.COMPLETED
    assert res.run.steps == 2
    assert res.run.verify_failures == 1
    assert res.request.references.resolved_item_ids == ["P001"]

    # Feedback message was injected on step 2
    assert "<completion_check passed=\"false\">" in model.runnable.calls[1][-1].content

    # JSONL trace recorded completion_check fail then pass
    trace_lines = [
        json.loads(line)
        for line in Path(res.run.trace_path).read_text(encoding="utf-8").splitlines()
    ]
    checks = [e for e in trace_lines if e["event"] == "completion_check"]
    assert [c["passed"] for c in checks] == [False, True]


def test_persistent_invalid_reference_stops_stuck_and_strips_id(tmp_path: Path) -> None:
    bad = InterpretedRequest(
        raw_query="Cái đầu tiên",
        intent="ask_detail",
        language="vi",
        search_query="P999",
        rewritten_query="Xem P999",
        references=ReferenceResolution(is_followup=True, resolved_item_ids=["P999"]),
    )
    model = ScriptedModel([bad])
    cfg = Config(runs_dir=tmp_path / ".runs", max_verify_failures=2, enable_trace=True)
    agent = InterpreterAgent(llm=model, config=cfg)

    res = agent.interpret_with_trace(
        "Cái đầu tiên",
        last_recommended_items=[{"product_id": "P001", "title": "Dầu gội Bạch Mai"}],
    )

    assert res.run.reason == TerminationReason.STUCK
    assert res.run.verify_failures == 2
    assert res.request.references.resolved_item_ids == []  # G7 stripped P999


def test_short_circuit_writes_trace_without_model(tmp_path: Path) -> None:
    cfg = Config(runs_dir=tmp_path / ".runs", enable_trace=True)
    agent = InterpreterAgent(llm=None, config=cfg)

    res = agent.interpret_with_trace("c")

    assert res.run.reason == TerminationReason.SHORT_CIRCUITED
    assert res.completed is True
    assert res.request.intent == "clarify"
    assert Path(res.run.trace_path).exists()


def test_schema_forbids_extra_fields() -> None:
    try:
        InterpretedRequest(
            raw_query="x",
            intent="recommend",
            language="vi",
            search_query="x",
            rewritten_query="x",
            unexpected_field="boom",  # type: ignore[call-arg]
        )
    except ValidationError:
        return
    raise AssertionError("Expected ValidationError for extra field")


def test_langgraph_node_emits_interpreter_run_telemetry(tmp_path: Path) -> None:
    req = InterpretedRequest(
        raw_query="Tìm dầu gội",
        intent="recommend",
        language="vi",
        search_query="dầu gội",
        rewritten_query="Tìm dầu gội",
    )
    cfg = Config(runs_dir=tmp_path / ".runs", enable_trace=False)
    agent = InterpreterAgent(llm=ScriptedModel([req]), config=cfg)
    node = make_interpreter_node(agent)

    update = node({"user_message": "Tìm dầu gội"})
    assert update["interpreted_request"]["intent"] == "recommend"
    assert update["interpreter_run"]["reason"] == "completed"
    assert update["interpreter_run"]["steps"] == 1
