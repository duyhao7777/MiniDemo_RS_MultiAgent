"""Guardrails: tool allowlist and human approval for sensitive tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.item.agent import ItemAgent
from agents.item.guardrails import Guardrails
from agents.item.harness import AgentHarness
from agents.item.schemas import TerminationReason
from agents.item.tools import build_item_tools
from agents.item.vector_space import ItemIndex

from helpers import (
    FINAL,
    QUERY_FINAL,
    ScriptedModel,
    ai_text,
    ai_tools,
    make_config,
    make_harness,
    tool_call,
    tool_observations,
)

ALL_TOOLS = {
    "list_products",
    "get_product",
    "compute_item_vector",
    "find_similar_items",
    "search_items",
}


def test_tool_not_in_allowlist_is_rejected(
    workspace: Path, index: ItemIndex, catalog_path: Path, artifact_path: Path
) -> None:
    responses = [
        ai_tools(tool_call("delete_catalog", {"confirm": True})),
        ai_text("Không có tool đó."),
    ]
    harness, model = make_harness(workspace, responses, index, catalog_path, artifact_path)

    result = harness.run("Xóa catalog")

    assert result.reason is TerminationReason.COMPLETED
    observations = tool_observations(model, 1)
    assert observations[0]["ok"] is False
    assert "allowlist" in observations[0]["error"]


def test_tool_requiring_approval_stops_for_human(
    workspace: Path, index: ItemIndex, catalog_path: Path, artifact_path: Path
) -> None:
    responses = [ai_tools(tool_call("compute_item_vector", {"product_id": "P001"}))]
    harness, _ = make_harness(
        workspace,
        responses,
        index,
        catalog_path,
        artifact_path,
        approval_required=frozenset({"compute_item_vector"}),
    )

    result = harness.run("Tính vector cho P001.")

    assert result.reason is TerminationReason.NEEDS_HUMAN
    assert result.tool_calls == 1
    assert not (workspace / "vectors" / "P001.json").exists()


def _run_compute_with_approver(
    workspace: Path,
    index: ItemIndex,
    catalog_path: Path,
    artifact_path: Path,
    approve: bool,
):
    responses = [
        ai_tools(tool_call("compute_item_vector", {"product_id": "P001"})),
        ai_text("Đã xử lý xong."),
    ]
    config = make_config(workspace, catalog_path, artifact_path)
    model = ScriptedModel(responses, FINAL)
    guardrails = Guardrails(
        ALL_TOOLS,
        approval_required={"compute_item_vector"},
        approver=lambda name, args: approve,
    )
    harness = AgentHarness(
        model=model,
        tools=build_item_tools(index, workspace),
        config=config,
        guardrails=guardrails,
    )
    return harness.run("Tính vector cho P001."), model


def test_approver_can_allow_tool(
    workspace: Path, index: ItemIndex, catalog_path: Path, artifact_path: Path
) -> None:
    result, _ = _run_compute_with_approver(
        workspace, index, catalog_path, artifact_path, approve=True
    )

    assert result.reason is TerminationReason.COMPLETED
    assert (workspace / "vectors" / "P001.json").is_file()


def test_approver_can_deny_tool(
    workspace: Path, index: ItemIndex, catalog_path: Path, artifact_path: Path
) -> None:
    result, model = _run_compute_with_approver(
        workspace, index, catalog_path, artifact_path, approve=False
    )

    assert result.reason is TerminationReason.COMPLETED
    observations = tool_observations(model, 1)
    assert observations[0]["ok"] is False
    assert "denied" in observations[0]["error"]
    assert not (workspace / "vectors" / "P001.json").exists()


def test_approver_exception_fails_closed_for_human(
    workspace: Path, index: ItemIndex, catalog_path: Path, artifact_path: Path
) -> None:
    def broken_approver(name: str, args: dict) -> bool:
        raise RuntimeError("approver service down")

    config = make_config(workspace, catalog_path, artifact_path)
    model = ScriptedModel(
        [ai_tools(tool_call("compute_item_vector", {"product_id": "P001"}))],
        FINAL,
    )
    guardrails = Guardrails(
        ALL_TOOLS,
        approval_required={"compute_item_vector"},
        approver=broken_approver,
    )
    harness = AgentHarness(
        model=model,
        tools=build_item_tools(index, workspace),
        config=config,
        guardrails=guardrails,
    )

    result = harness.run("Tính vector cho P001.")

    assert result.reason is TerminationReason.NEEDS_HUMAN
    assert "Approver failed" in result.detail
    assert not (workspace / "vectors" / "P001.json").exists()


def test_guardrails_reject_non_callable_approver() -> None:
    with pytest.raises(TypeError, match="approver"):
        Guardrails({"search_items"}, approver="not-callable")  # type: ignore[arg-type]


def test_item_agent_forwards_custom_guardrails(
    workspace: Path, index: ItemIndex, catalog_path: Path, artifact_path: Path
) -> None:
    query = "dầu gội bồ kết"
    model = ScriptedModel(
        [ai_tools(tool_call("search_items", {"query": query, "k": 2}))],
        QUERY_FINAL,
    )
    guardrails = Guardrails(ALL_TOOLS, approval_required={"search_items"})
    agent = ItemAgent(
        make_config(workspace, catalog_path, artifact_path),
        model=model,
        guardrails=guardrails,
    )

    result = agent.search_query(query, k=2)

    assert not result.completed
    assert result.run.reason is TerminationReason.NEEDS_HUMAN
    assert result.matches is None
    assert not (workspace / "search").exists()
