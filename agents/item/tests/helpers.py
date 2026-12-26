"""Shared test helpers: a scripted fake model and harness factory (no API key needed)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from agents.item.config import Config
from agents.item.harness import AgentHarness
from agents.item.tools import build_item_tools
from agents.item.vector_space import ItemIndex

FINAL = {
    "answer": "Đã tính vector cho P001 và ghi vectors/P001.json.",
    "evidence": ["get_product P001", "compute_item_vector P001", "vectors/P001.json"],
    "files_written": ["vectors/P001.json"],
}

SIMILAR_FINAL = {
    "answer": "Đã tìm item tương tự cho P001 và ghi similar/P001.json.",
    "evidence": ["find_similar_items P001", "similar/P001.json"],
    "files_written": ["similar/P001.json"],
}

QUERY_FINAL = {
    "answer": "Đã tìm item phù hợp với truy vấn và ghi search/<hash>.json.",
    "evidence": ["search_items", "search/<hash>.json"],
    "files_written": ["search/<hash>.json"],
}


def tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "args": args,
        "id": f"call_{uuid.uuid4().hex[:8]}",
        "type": "tool_call",
    }


def ai_tools(*calls: dict[str, Any], usage: tuple[int, int] = (10, 5)) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=list(calls),
        usage_metadata={
            "input_tokens": usage[0],
            "output_tokens": usage[1],
            "total_tokens": sum(usage),
        },
    )


def ai_text(text: str, usage: tuple[int, int] = (10, 5)) -> AIMessage:
    return AIMessage(
        content=text,
        usage_metadata={
            "input_tokens": usage[0],
            "output_tokens": usage[1],
            "total_tokens": sum(usage),
        },
    )


class ScriptedModel:
    """Drop-in fake for Gemini: returns pre-scripted responses and records prompts."""

    def __init__(self, responses: list[Any], final: Any) -> None:
        self.responses = list(responses)
        self.final = final
        self.prompts_seen: list[list[Any]] = []

    def bind_tools(self, tools: Any) -> ScriptedModel:
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.prompts_seen.append(list(messages))
        if not self.responses:
            raise AssertionError("ScriptedModel ran out of responses")
        item = self.responses.pop(0)
        return item(messages) if callable(item) else item

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        model = self

        class _Structured:
            def invoke(self, messages: list[Any]) -> Any:
                result = model.final
                if callable(result):
                    result = result(messages)
                if isinstance(result, Exception):
                    raise result
                if isinstance(result, dict):
                    # Mimic LangChain include_raw=True: {raw, parsed, parsing_error}
                    if "parsed" in result:
                        parsed = result.get("parsed")
                        return {
                            "raw": result.get("raw"),
                            "parsed": schema.model_validate(parsed) if parsed is not None else None,
                            "parsing_error": result.get("parsing_error"),
                        }
                    return schema.model_validate(result)
                return result

        return _Structured()


def make_config(
    workspace: Path, catalog_path: Path, artifact_path: Path, **overrides: Any
) -> Config:
    return Config(
        echo_trace=False,
        workspace=workspace,
        runs_dir=workspace.parent / ".runs",
        catalog_path=catalog_path,
        artifact_path=artifact_path,
        **overrides,
    )


def make_harness(
    workspace: Path,
    responses: list[Any],
    index: ItemIndex,
    catalog_path: Path,
    artifact_path: Path,
    final: Any = FINAL,
    **config_kwargs: Any,
) -> tuple[AgentHarness, ScriptedModel]:
    config = make_config(workspace, catalog_path, artifact_path, **config_kwargs)
    model = ScriptedModel(responses, final)
    harness = AgentHarness(
        model=model,
        tools=build_item_tools(index, workspace),
        config=config,
    )
    return harness, model


def tool_observations(model: ScriptedModel, prompt_index: int) -> list[dict[str, Any]]:
    return [
        json.loads(message.content)
        for message in model.prompts_seen[prompt_index]
        if isinstance(message, ToolMessage)
    ]


def trace_events(result: Any) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(result.trace_path).read_text(encoding="utf-8").splitlines()
    ]
