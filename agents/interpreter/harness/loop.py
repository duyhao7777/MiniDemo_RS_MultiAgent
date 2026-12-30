"""Interpreter Agent Harness: Guardrails -> Context -> Model -> Verify/Reflect -> Fallback."""

from __future__ import annotations

import logging
import time
from typing import Any

from ..completion import (
    apply_post_llm_rules,
    completion_feedback,
    verify_interpreted_request,
)
from ..config import Config
from ..context import build_context
from ..finalizer import invoke_structured_request
from ..guardrails import Guardrails, detect_language
from ..memory import Memory
from ..observability import Tracer, new_run_id
from ..prompts import build_system_prompt
from ..schemas import (
    InterpretedRequest,
    InterpreterInput,
    InterpreterResult,
    RunInfo,
    TerminationReason,
)
from ..termination import TerminationPolicy

logger = logging.getLogger(__name__)


def build_fallback_request(inp: InterpreterInput, reason: str) -> InterpretedRequest:
    """Return a safe non-crashing InterpretedRequest when the model cannot complete."""
    raw_query = inp.user_message.strip()
    return InterpretedRequest(
        raw_query=raw_query,
        intent="recommend",
        language=detect_language(raw_query),
        search_query=raw_query,
        rewritten_query=raw_query,
        routing_hints=["user_agent", "item_agent"],
        confidence=0.3,
        reasoning_summary="Kích hoạt fallback an toàn do lỗi khi gọi Interpreter.",
        used_fallback=True,
        fallback_reason=reason,
    )


class InterpreterHarness:
    """Wrap a chat model with guardrails, memory, reflection verification, and JSONL tracing."""

    def __init__(
        self,
        model: Any | None,
        config: Config | None = None,
        *,
        guardrails: Guardrails | None = None,
        history_window: int | None = None,
        structured_method: str | None = None,
    ) -> None:
        self.model = model
        self.config = config or Config()
        self.guardrails = guardrails or Guardrails()
        self.history_window = (
            history_window if history_window is not None else self.config.history_window
        )
        self.structured_method = structured_method or self.config.structured_method

    def run(self, inp: InterpreterInput) -> InterpreterResult:
        cfg = self.config
        run_id = new_run_id()
        trace = Tracer(
            cfg.runs_dir / f"{run_id}.jsonl",
            echo=cfg.echo_trace,
            enabled=cfg.enable_trace,
        )
        policy = TerminationPolicy(cfg)
        started = time.perf_counter()

        trace.emit(
            "run_start",
            run_id=run_id,
            model=cfg.model,
            domain=inp.domain_context.domain_name,
            user_message=inp.user_message,
            history_count=len(inp.chat_history),
            last_items_count=len(inp.last_recommended_items),
        )

        def finish(
            reason: TerminationReason,
            request: InterpretedRequest,
            detail: str = "",
        ) -> InterpreterResult:
            elapsed = round(time.perf_counter() - started, 3)
            trace.emit(
                "run_end",
                reason=reason.value,
                detail=detail,
                steps=policy.steps,
                input_tokens=policy.input_tokens,
                output_tokens=policy.output_tokens,
                verify_failures=policy.verify_failures,
                elapsed_s=elapsed,
                intent=request.intent,
                used_fallback=request.used_fallback,
            )
            return InterpreterResult(
                run=RunInfo(
                    reason=reason,
                    detail=detail,
                    steps=policy.steps,
                    input_tokens=policy.input_tokens,
                    output_tokens=policy.output_tokens,
                    verify_failures=policy.verify_failures,
                    elapsed_s=elapsed,
                    trace_path=str(trace.path) if cfg.enable_trace else "",
                    run_id=run_id,
                ),
                request=request,
            )

        # Pre-LLM Guardrails (P1-P6: empty, noise, stray chars like "c", exact chitchat)
        decision = self.guardrails.check(inp)
        if not decision.allowed and decision.short_circuit is not None:
            trace.emit("guardrail_short_circuit", reason=decision.reason)
            return finish(
                TerminationReason.SHORT_CIRCUITED,
                decision.short_circuit,
                decision.reason,
            )

        if self.model is None:
            reason = "No model configured for InterpreterHarness."
            trace.emit("error", where="model_init", error=reason)
            return finish(TerminationReason.FALLBACK, build_fallback_request(inp, reason), reason)

        memory = Memory(
            inp,
            history_window=self.history_window,
            max_history_chars=cfg.max_history_chars,
            max_items_in_context=cfg.max_items_in_context,
        )
        system_prompt = build_system_prompt(inp.domain_context)
        last_candidate: InterpretedRequest | None = None

        while True:
            stop = policy.begin_step()
            if stop is not None:
                if last_candidate is not None:
                    sanitized = apply_post_llm_rules(last_candidate, inp)
                    return finish(stop.reason, sanitized, stop.detail)
                fallback = build_fallback_request(inp, stop.detail)
                return finish(stop.reason, fallback, stop.detail)

            step = policy.steps
            # B1 - Build context separating XML system instructions from data payload
            messages = build_context(memory, system_prompt)
            trace.emit("model_call", step=step, message_count=len(messages))

            # B2 - Invoke model with structured output (+ non-transient raw JSON fallback)
            call_started = time.perf_counter()
            try:
                candidate, raw_msg, used_raw = invoke_structured_request(
                    self.model,
                    messages,
                    inp,
                    method=self.structured_method,
                )
            except Exception as exc:
                logger.warning("InterpreterAgent failed (%s); returning fallback.", exc)
                trace.emit("error", step=step, where="model_call", error=f"{type(exc).__name__}: {exc}")
                fallback = build_fallback_request(inp, f"{type(exc).__name__}: {exc}")
                return finish(TerminationReason.FALLBACK, fallback, f"{type(exc).__name__}: {exc}")

            if raw_msg is not None:
                policy.record_usage(raw_msg)
            last_candidate = candidate
            trace.emit(
                "model_response",
                step=step,
                latency_s=round(time.perf_counter() - call_started, 3),
                used_raw_fallback=used_raw,
                intent=candidate.intent,
                input_tokens=policy.input_tokens,
                output_tokens=policy.output_tokens,
            )

            # B5 - Objective completion check in code (+ reflection repair if needed)
            passed, detail = verify_interpreted_request(candidate, inp)
            trace.emit("completion_check", step=step, passed=passed, detail=detail)
            if not passed:
                stop = policy.record_verify_failure(detail)
                if stop is not None:
                    sanitized = apply_post_llm_rules(candidate, inp)
                    return finish(stop.reason, sanitized, stop.detail)
                memory.add_feedback(completion_feedback(detail))
                continue

            sanitized = apply_post_llm_rules(candidate, inp)
            return finish(
                TerminationReason.COMPLETED,
                sanitized,
                "Completion criteria satisfied",
            )
