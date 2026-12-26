"""Termination: loop detection, step/token/tool budgets, and stuck verification."""

from __future__ import annotations

from pathlib import Path

from agents.item.schemas import TerminationReason
from agents.item.vector_space import ItemIndex

from helpers import ai_text, ai_tools, make_harness, tool_call


def _run(workspace, index, catalog_path, artifact_path, responses, **kwargs):
    harness, _ = make_harness(workspace, responses, index, catalog_path, artifact_path, **kwargs)
    return harness.run("Tính vector cho sản phẩm.")


def test_repeated_tool_call_terminates_loop(
    workspace: Path, index: ItemIndex, catalog_path: Path, artifact_path: Path
) -> None:
    responses = [
        ai_tools(tool_call("get_product", {"product_id": "P001"})),
        ai_tools(tool_call("get_product", {"product_id": "P001"})),
    ]

    result = _run(workspace, index, catalog_path, artifact_path, responses, max_repeated_tool_calls=1)

    assert result.reason is TerminationReason.LOOP_DETECTED
    assert result.steps == 2
    assert result.tool_calls == 2


def test_max_steps_terminates(
    workspace: Path, index: ItemIndex, catalog_path: Path, artifact_path: Path
) -> None:
    responses = [
        ai_tools(tool_call("get_product", {"product_id": "P001"})),
        ai_tools(tool_call("get_product", {"product_id": "P002"})),
    ]

    result = _run(workspace, index, catalog_path, artifact_path, responses, max_steps=2)

    assert result.reason is TerminationReason.MAX_STEPS
    assert result.steps == 2
    assert result.tool_calls == 2


def test_token_budget_terminates(
    workspace: Path, index: ItemIndex, catalog_path: Path, artifact_path: Path
) -> None:
    responses = [ai_tools(tool_call("get_product", {"product_id": "P001"}))]

    result = _run(workspace, index, catalog_path, artifact_path, responses, max_tokens=10)

    assert result.reason is TerminationReason.BUDGET_EXHAUSTED
    assert result.steps == 1
    assert result.input_tokens == 10
    assert result.output_tokens == 5


def test_tool_call_budget_terminates(
    workspace: Path, index: ItemIndex, catalog_path: Path, artifact_path: Path
) -> None:
    responses = [
        ai_tools(
            tool_call("get_product", {"product_id": "P001"}),
            tool_call("get_product", {"product_id": "P002"}),
        )
    ]

    result = _run(workspace, index, catalog_path, artifact_path, responses, max_tool_calls=1)

    assert result.reason is TerminationReason.BUDGET_EXHAUSTED
    assert result.steps == 1
    assert result.tool_calls == 1


def test_repeated_verify_failure_ends_stuck(
    workspace: Path, index: ItemIndex, catalog_path: Path, artifact_path: Path
) -> None:
    responses = [ai_text("Lần 1"), ai_text("Lần 2"), ai_text("Lần 3")]
    harness, _ = make_harness(workspace, responses, index, catalog_path, artifact_path)

    result = harness.run(
        "Tính vector cho P001.",
        verify=lambda: (False, "chưa có file vectors/P001.json"),
    )

    assert result.reason is TerminationReason.STUCK
    assert result.steps == 3
