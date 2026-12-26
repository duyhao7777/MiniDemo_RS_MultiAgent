"""Agent loop (B1-B5): Context -> Model -> Tool -> Observation -> Termination."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from ..completion import completion_feedback, run_verify
from ..config import Config
from ..context import build_context
from ..finalizer import extract_final_answer
from ..guardrails import Guardrails
from ..memory import Memory, text_of
from ..observability import Tracer, new_run_id
from ..prompts import build_system_prompt
from ..schemas import (
    AgentResult,
    FinalAnswer,
    TerminationReason,
    ToolObservation,
    VerifyFn,
)
from ..termination import TerminationPolicy


def run_tool(tool_map: dict[str, Any], name: str, args: dict[str, Any]) -> ToolObservation:
    """Execute a model-requested tool call; every error becomes an ok=False observation."""
    if name not in tool_map:
        return ToolObservation(ok=False, tool=name, error=f"Tool not found: '{name}'")
    try:
        result = tool_map[name].invoke(args)
        return ToolObservation(ok=True, tool=name, result=result)
    except Exception as exc:
        return ToolObservation(ok=False, tool=name, error=f"{type(exc).__name__}: {exc}")


class AgentHarness:
    """Wrap a model with tools, memory, guardrails, tracing, and a bounded loop."""

    def __init__(
        self,
        model: Any,
        tools: list[Any],
        config: Config | None = None,
        system_prompt: str | None = None,
        guardrails: Guardrails | None = None,
    ) -> None:
        self.model = model
        self.tools = list(tools)
        self.config = config or Config()
        self.tool_map = {tool.name: tool for tool in self.tools}
        self.guardrails = guardrails or Guardrails(
            self.tool_map.keys(), self.config.approval_required
        )
        self.system_prompt = system_prompt or build_system_prompt(self.config.workspace)

    def run(self, task: str, verify: VerifyFn | None = None) -> AgentResult:
        cfg = self.config
        run_id = new_run_id()
        trace = Tracer(cfg.runs_dir / f"{run_id}.jsonl", echo=cfg.echo_trace)
        policy = TerminationPolicy(cfg)
        memory = Memory(
            max_observation_chars=cfg.max_observation_chars,
            compact_after_messages=cfg.compact_after_messages,
            keep_recent_messages=cfg.keep_recent_messages,
        )
        memory.add(HumanMessage(content=task))
        started = time.perf_counter()
        trace.emit(
            "run_start",
            run_id=run_id,
            model=cfg.model,
            task=task,
            tools=sorted(self.tool_map),
        )

        def finish(
            reason: TerminationReason,
            detail: str = "",
            answer: FinalAnswer | None = None,
        ) -> AgentResult:
            elapsed = round(time.perf_counter() - started, 3)
            trace.emit(
                "run_end",
                reason=reason.value,
                detail=detail,
                steps=policy.steps,
                tool_calls=policy.tool_calls,
                input_tokens=policy.input_tokens,
                output_tokens=policy.output_tokens,
                elapsed_s=elapsed,
            )
            return AgentResult(
                reason=reason,
                detail=detail,
                answer=answer,
                steps=policy.steps,
                tool_calls=policy.tool_calls,
                input_tokens=policy.input_tokens,
                output_tokens=policy.output_tokens,
                elapsed_s=elapsed,
                trace_path=str(trace.path),
                run_id=run_id,
            )

        try:
            model_with_tools = self.model.bind_tools(self.tools)
        except Exception as exc:
            trace.emit("error", where="bind_tools", error=str(exc))
            return finish(TerminationReason.ERROR, f"Failed to bind tools: {exc}")

        while True:
            # Stop checks before starting a new step: step limit or token budget.
            stop = policy.begin_step()
            if stop is not None:
                return finish(stop.reason, stop.detail)
            step = policy.steps

            # Compact long history before rebuilding context.
            if memory.needs_compact():
                try:
                    if memory.compact(self.model):
                        trace.emit(
                            "memory_compacted",
                            step=step,
                            message_count=len(memory.messages),
                        )
                except Exception as exc:
                    trace.emit("memory_compaction_failed", step=step, error=str(exc))

            # B1 - build context from system prompt and memory.
            messages = build_context(memory, self.system_prompt)

            # B2 - model decides whether to call tools or produce the final candidate.
            trace.emit("model_call", step=step, message_count=len(messages))
            call_started = time.perf_counter()
            try:
                ai: AIMessage = model_with_tools.invoke(messages)
            except Exception as exc:
                trace.emit("error", step=step, where="model_call", error=str(exc))
                return finish(TerminationReason.ERROR, f"Model call failed: {exc}")
            policy.record_usage(ai)

            calls = list(getattr(ai, "tool_calls", []) or [])
            trace.emit(
                "model_response",
                step=step,
                latency_s=round(time.perf_counter() - call_started, 3),
                tool_calls=[call.get("name") for call in calls],
                content_chars=len(text_of(ai.content)),
                input_tokens=policy.input_tokens,
                output_tokens=policy.output_tokens,
            )

            if calls:
                memory.add(ai)
                for index, call in enumerate(calls):
                    name = call.get("name", "")
                    args = call.get("args", {}) or {}
                    call_id = call.get("id") or f"call_{step}_{index}"

                    # Check tool-call budget and repeated-call loop before executing.
                    stop = policy.register_tool_call(name, args)
                    if stop is not None:
                        trace.emit(
                            "loop_or_budget_stop",
                            step=step,
                            tool=name,
                            args=args,
                            reason=stop.reason.value,
                        )
                        return finish(stop.reason, stop.detail)

                    # B3 - check guardrails, then execute the tool.
                    trace.emit("tool_call", step=step, tool=name, args=args)
                    decision = self.guardrails.check(name, args)
                    if not decision.allowed and decision.needs_approval:
                        trace.emit(
                            "guardrail_needs_human",
                            step=step,
                            tool=name,
                            reason=decision.reason,
                        )
                        return finish(TerminationReason.NEEDS_HUMAN, decision.reason)

                    tool_started = time.perf_counter()
                    if decision.allowed:
                        observation = run_tool(self.tool_map, name, args)
                    else:
                        observation = ToolObservation(
                            ok=False, tool=name, error=decision.reason
                        )

                    # B4 - write the JSON observation into memory for the next step.
                    memory.add_observation(call_id, name, observation)

                    if decision.allowed:
                        trace.emit(
                            "tool_result",
                            step=step,
                            tool=name,
                            ok=observation.ok,
                            latency_s=round(time.perf_counter() - tool_started, 3),
                            result=observation.result if observation.ok else None,
                            error=observation.error,
                        )
                    else:
                        trace.emit(
                            "guardrail_denied",
                            step=step,
                            tool=name,
                            reason=decision.reason,
                        )
                continue

            # No tool calls: this is a candidate final answer.
            final_text = text_of(ai.content).strip()
            if final_text:
                memory.add(ai)
            trace.emit("final_candidate", step=step, text=final_text)

            # B5 - completion criteria are checked in code on the real workspace state.
            if verify is not None:
                passed, detail = run_verify(verify)
                trace.emit("completion_check", step=step, passed=passed, detail=detail)
                if not passed:
                    stop = policy.record_verify_failure(detail)
                    if stop is not None:
                        return finish(stop.reason, stop.detail)
                    memory.add(completion_feedback(detail))
                    continue

            # Structured output - extract FinalAnswer validated by the Pydantic schema.
            extract_started = time.perf_counter()
            try:
                answer, raw_message = extract_final_answer(
                    self.model, task, memory.messages, final_text
                )
                policy.record_usage(raw_message)
            except Exception as exc:
                trace.emit("error", step=step, where="finalize", error=str(exc))
                return finish(
                    TerminationReason.ERROR,
                    f"Could not produce a valid FinalAnswer: {exc}",
                )

            trace.emit(
                "final_answer",
                step=step,
                latency_s=round(time.perf_counter() - extract_started, 3),
                answer=answer.model_dump(),
            )
            return finish(
                TerminationReason.COMPLETED,
                "Completion criteria satisfied",
                answer=answer,
            )
