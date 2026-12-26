"""Agent loop: success path returns vector; failed verification triggers reflection."""

from __future__ import annotations

from pathlib import Path

from agents.item.agent import ItemAgent
from agents.item.schemas import TerminationReason
from agents.item.tasks import prepare_query_task, prepare_similar_task
from agents.item.vector_space import ItemIndex

from helpers import (
    FINAL,
    QUERY_FINAL,
    SIMILAR_FINAL,
    ScriptedModel,
    ai_text,
    ai_tools,
    make_config,
    make_harness,
    tool_call,
    tool_observations,
    trace_events,
)


def test_success_loop_returns_verified_item_vector(
    workspace: Path,
    index: ItemIndex,
    catalog_path: Path,
    artifact_path: Path,
) -> None:
    responses = [
        ai_tools(
            tool_call("get_product", {"product_id": "P001"}),
            tool_call("compute_item_vector", {"product_id": "P001"}),
        ),
        ai_text("Đã tính vector cho P001."),
    ]
    config = make_config(workspace, catalog_path, artifact_path)
    model = ScriptedModel(responses, FINAL)
    agent = ItemAgent(config, model=model)

    result = agent.vectorize("P001")

    assert result.completed
    assert result.run.reason is TerminationReason.COMPLETED
    assert result.item == index.vector_for("P001")
    assert result.run.steps == 2
    assert result.run.tool_calls == 2
    assert result.run.input_tokens == 20
    assert result.run.output_tokens == 10
    assert (workspace / "vectors" / "P001.json").is_file()

    events = [event["event"] for event in trace_events(result.run)]
    assert events[0] == "run_start" and events[-1] == "run_end"
    for expected in ("model_call", "tool_call", "tool_result", "completion_check", "final_answer"):
        assert expected in events

    observations = tool_observations(model, 1)
    assert [obs["tool"] for obs in observations] == ["get_product", "compute_item_vector"]
    assert all(obs["ok"] for obs in observations)


def test_failed_verification_feeds_back_and_agent_fixes(
    workspace: Path,
    index: ItemIndex,
    catalog_path: Path,
    artifact_path: Path,
) -> None:
    responses = [
        ai_text("Đã xong."),  # No vector file yet -> verification must fail.
        ai_tools(tool_call("compute_item_vector", {"product_id": "P001"})),
        ai_text("Đã tính lại và ghi vector P001."),
    ]
    harness, model = make_harness(
        workspace, responses, index, catalog_path, artifact_path
    )
    goal, verify = _prepare(workspace, index, "P001")

    result = harness.run(goal, verify=verify)

    assert result.reason is TerminationReason.COMPLETED
    assert result.steps == 3
    assert result.tool_calls == 1
    checks = [event["passed"] for event in trace_events(result) if event["event"] == "completion_check"]
    assert checks == [False, True]

    # The second prompt includes the completion feedback message.
    second_prompt = model.prompts_seen[1]
    assert any('completion_check passed="false"' in str(message.content) for message in second_prompt)


def test_unknown_product_tool_error_is_observed_then_recovered(
    workspace: Path,
    index: ItemIndex,
    catalog_path: Path,
    artifact_path: Path,
) -> None:
    responses = [
        ai_tools(tool_call("compute_item_vector", {"product_id": "P999"})),
        ai_tools(tool_call("compute_item_vector", {"product_id": "P001"})),
        ai_text("Đã tính cho P001."),
    ]
    harness, model = make_harness(
        workspace, responses, index, catalog_path, artifact_path
    )
    goal, verify = _prepare(workspace, index, "P001")

    result = harness.run(goal, verify=verify)

    assert result.reason is TerminationReason.COMPLETED
    observations = tool_observations(model, 1)
    assert observations[0]["ok"] is False
    assert "Unknown product_id" in observations[0]["error"]
    assert (workspace / "vectors" / "P001.json").is_file()


def _prepare(workspace: Path, index: ItemIndex, product_id: str):
    from agents.item.tasks import prepare_item_task

    return prepare_item_task(product_id, index, workspace)


def test_similarize_returns_verified_similar_items(
    workspace: Path,
    index: ItemIndex,
    catalog_path: Path,
    artifact_path: Path,
) -> None:
    responses = [
        ai_tools(tool_call("find_similar_items", {"product_id": "P001", "k": 2})),
        ai_text("Đã tìm 2 sản phẩm tương tự cho P001."),
    ]
    config = make_config(workspace, catalog_path, artifact_path)
    model = ScriptedModel(responses, SIMILAR_FINAL)
    agent = ItemAgent(config, model=model)

    result = agent.similarize("P001", k=2)

    assert result.completed
    assert result.run.reason is TerminationReason.COMPLETED
    assert result.similar == index.similar_payload("P001", k=2)
    assert result.run.steps == 2
    assert result.run.tool_calls == 1
    assert (workspace / "similar" / "P001.json").is_file()

    events = [event["event"] for event in trace_events(result.run)]
    for expected in ("model_call", "tool_call", "tool_result", "completion_check", "final_answer"):
        assert expected in events
    observations = tool_observations(model, 1)
    assert [obs["tool"] for obs in observations] == ["find_similar_items"]
    assert observations[0]["ok"] is True


def test_similar_task_reflection_then_fix(
    workspace: Path,
    index: ItemIndex,
    catalog_path: Path,
    artifact_path: Path,
) -> None:
    responses = [
        ai_text("Đã xong."),  # No similar file yet -> verification fails.
        ai_tools(tool_call("find_similar_items", {"product_id": "P001", "k": 2})),
        ai_text("Đã tìm lại và ghi similar/P001.json."),
    ]
    harness, model = make_harness(
        workspace, responses, index, catalog_path, artifact_path, final=SIMILAR_FINAL
    )
    goal, verify = prepare_similar_task("P001", 2, None, index, workspace)

    result = harness.run(goal, verify=verify)

    assert result.reason is TerminationReason.COMPLETED
    assert result.steps == 3
    assert result.tool_calls == 1
    checks = [event["passed"] for event in trace_events(result) if event["event"] == "completion_check"]
    assert checks == [False, True]
    assert any(
        'completion_check passed="false"' in str(message.content)
        for message in model.prompts_seen[1]
    )


def test_item_agent_exposes_deterministic_similar_api(
    workspace: Path,
    index: ItemIndex,
    catalog_path: Path,
    artifact_path: Path,
) -> None:
    model = ScriptedModel([], SIMILAR_FINAL)
    agent = ItemAgent(make_config(workspace, catalog_path, artifact_path), model=model)

    assert agent.find_similar_items("P001", k=2) == index.similar_payload("P001", k=2).items


def test_search_query_returns_verified_matches(
    workspace: Path,
    index: ItemIndex,
    catalog_path: Path,
    artifact_path: Path,
) -> None:
    query = "dầu gội bồ kết"
    responses = [
        ai_tools(tool_call("search_items", {"query": query, "k": 2})),
        ai_text("Đã tìm thấy các sản phẩm phù hợp với truy vấn."),
    ]
    config = make_config(workspace, catalog_path, artifact_path)
    model = ScriptedModel(responses, QUERY_FINAL)
    agent = ItemAgent(config, model=model)

    result = agent.search_query(query, k=2)

    assert result.completed
    assert result.run.reason is TerminationReason.COMPLETED
    assert result.matches == index.search_payload(query, k=2)
    assert result.matches.items[0].product_id == "P002"
    assert result.run.steps == 2
    assert result.run.tool_calls == 1

    # The exact hashed path comes from search_output_path; verify via tool observation.
    observations = tool_observations(model, 1)
    assert [obs["tool"] for obs in observations] == ["search_items"]
    assert observations[0]["ok"] is True
    relative_path = observations[0]["result"]["output_path"]
    assert (workspace / relative_path).is_file()

    events = [event["event"] for event in trace_events(result.run)]
    for expected in ("model_call", "tool_call", "tool_result", "completion_check", "final_answer"):
        assert expected in events


def test_search_query_reflection_then_fix(
    workspace: Path,
    index: ItemIndex,
    catalog_path: Path,
    artifact_path: Path,
) -> None:
    query = "dầu gội bồ kết"
    responses = [
        ai_text("Đã xong."),  # No search file yet -> verification fails.
        ai_tools(tool_call("search_items", {"query": query, "k": 2})),
        ai_text("Đã tìm lại và ghi file search."),
    ]
    harness, model = make_harness(
        workspace, responses, index, catalog_path, artifact_path, final=QUERY_FINAL
    )
    goal, verify = prepare_query_task(query, 2, None, index, workspace)

    result = harness.run(goal, verify=verify)

    assert result.reason is TerminationReason.COMPLETED
    assert result.steps == 3
    assert result.tool_calls == 1
    checks = [event["passed"] for event in trace_events(result) if event["event"] == "completion_check"]
    assert checks == [False, True]
    assert any(
        'completion_check passed="false"' in str(message.content)
        for message in model.prompts_seen[1]
    )


def test_item_agent_exposes_deterministic_search_api(
    workspace: Path,
    index: ItemIndex,
    catalog_path: Path,
    artifact_path: Path,
) -> None:
    model = ScriptedModel([], QUERY_FINAL)
    agent = ItemAgent(make_config(workspace, catalog_path, artifact_path), model=model)

    query = "sữa rửa mặt cho da dầu mụn"
    assert agent.search_items(query, k=2) == index.search_payload(query, k=2).items
