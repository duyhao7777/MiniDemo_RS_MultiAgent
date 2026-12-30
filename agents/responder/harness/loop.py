"""Responder Agent Harness: Guardrails -> Context -> Model -> Grounding Verify/Reflect -> Fallback."""

from __future__ import annotations

import logging
import time
from typing import Any

from ..completion import (
    check_response_completion,
    completion_feedback,
    verify_grounding,
)
from ..config import Config
from ..context import build_context
from ..finalizer import invoke_drafted_response
from ..guardrails import Guardrails, build_deterministic_output
from ..memory import Memory
from ..observability import Tracer, new_run_id
from ..prompts import build_system_prompt
from ..schemas import (
    ResponderInput,
    ResponderOutput,
    ResponderResult,
    RunInfo,
    TerminationReason,
)
from ..termination import TerminationPolicy

logger = logging.getLogger(__name__)


class ResponderHarness:
    """Wrap a chat model with mode guardrails, grounding reflection loop, fallback, and tracing."""

    def __init__(
        self,
        model: Any | None,
        config: Config | None = None,
        *,
        guardrails: Guardrails | None = None,
        history_window: int | None = None,
        structured_method: str | None = None,
        use_llm_for_simple_modes: bool | None = None,
    ) -> None:
        self.model = model
        self.config = config or Config()
        use_llm_simple = (
            use_llm_for_simple_modes
            if use_llm_for_simple_modes is not None
            else self.config.use_llm_for_simple_modes
        )
        self.guardrails = guardrails or Guardrails(use_llm_for_simple_modes=use_llm_simple)
        self.history_window = (
            history_window if history_window is not None else self.config.history_window
        )
        self.structured_method = structured_method or self.config.structured_method

    def run(self, inp: ResponderInput) -> ResponderResult:
        cfg = self.config
        run_id = new_run_id()
        trace = Tracer(
            cfg.runs_dir / f"{run_id}.jsonl",
            echo=cfg.echo_trace,
            enabled=cfg.enable_trace,
        )
        policy = TerminationPolicy(cfg)
        started = time.perf_counter()

        decision = self.guardrails.check(inp)
        mode = decision.mode

        trace.emit(
            "run_start",
            run_id=run_id,
            model=cfg.model,
            mode=mode,
            language=inp.language,
            items_count=len(inp.recommended_items),
        )

        def finish(
            reason: TerminationReason,
            output: ResponderOutput,
            detail: str = "",
        ) -> ResponderResult:
            elapsed = round(time.perf_counter() - started, 3)
            trace.emit(
                "run_end",
                reason=reason.value,
                detail=detail,
                mode=output.mode,
                steps=policy.steps,
                input_tokens=policy.input_tokens,
                output_tokens=policy.output_tokens,
                verify_failures=policy.verify_failures,
                elapsed_s=elapsed,
                grounding_verified=output.grounding_verified,
                ungrounded_item_ids=output.ungrounded_item_ids,
                used_fallback=output.used_fallback,
            )
            return ResponderResult(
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
                output=output,
            )

        # Pre-LLM Zero-LLM Guardrails (error / clarification / no_results)
        if not decision.allowed and decision.short_circuit is not None:
            trace.emit("guardrail_short_circuit", mode=mode, reason=decision.reason)
            return finish(
                TerminationReason.SHORT_CIRCUITED,
                decision.short_circuit,
                decision.reason,
            )

        if self.model is None:
            reason = "No model configured for ResponderHarness."
            trace.emit("error", where="model_init", error=reason)
            fallback = build_deterministic_output(
                inp, mode, used_fallback=True, fallback_reason=reason
            )
            return finish(TerminationReason.FALLBACK, fallback, reason)

        memory = Memory(
            inp,
            history_window=self.history_window,
            max_history_chars=cfg.max_history_chars,
        )
        system_prompt = build_system_prompt(inp.domain_name, mode, inp.language)
        last_verified: ResponderOutput | None = None

        while True:
            stop = policy.begin_step()
            if stop is not None:
                if last_verified is not None:
                    return finish(stop.reason, last_verified, stop.detail)
                fallback = build_deterministic_output(
                    inp, mode, used_fallback=True, fallback_reason=stop.detail
                )
                return finish(stop.reason, fallback, stop.detail)

            step = policy.steps
            # B1 - Build context separating XML system prompt from verified_data payload
            messages = build_context(memory, mode, system_prompt)
            trace.emit("model_call", step=step, mode=mode, message_count=len(messages))

            # B2 - Invoke model for structured DraftedResponse
            call_started = time.perf_counter()
            try:
                draft, raw_msg, used_raw = invoke_drafted_response(
                    self.model,
                    messages,
                    inp,
                    mode,
                    method=self.structured_method,
                )
                if not draft.message.strip():
                    raise ValueError("DraftedResponse.message is empty.")
            except Exception as exc:
                logger.warning("ResponderAgent failed (%s); returning deterministic fallback.", exc)
                trace.emit(
                    "error",
                    step=step,
                    where="model_call",
                    error=f"{type(exc).__name__}: {exc}",
                )
                fallback = build_deterministic_output(
                    inp,
                    mode,
                    used_fallback=True,
                    fallback_reason=f"{type(exc).__name__}: {exc}",
                )
                return finish(
                    TerminationReason.FALLBACK,
                    fallback,
                    f"{type(exc).__name__}: {exc}",
                )

            if raw_msg is not None:
                policy.record_usage(raw_msg)
            trace.emit(
                "model_response",
                step=step,
                latency_s=round(time.perf_counter() - call_started, 3),
                used_raw_fallback=used_raw,
                referenced_item_ids=draft.referenced_item_ids,
                input_tokens=policy.input_tokens,
                output_tokens=policy.output_tokens,
            )

            # B5 - Grounding verification in code (+ reflection self-repair on hallucinated IDs!)
            verified_output = verify_grounding(draft, inp, mode)
            last_verified = verified_output
            passed, detail = check_response_completion(verified_output, inp)
            trace.emit("completion_check", step=step, passed=passed, detail=detail)

            if not passed:
                stop = policy.record_verify_failure(detail)
                if stop is not None:
                    return finish(stop.reason, verified_output, stop.detail)
                memory.add_feedback(completion_feedback(detail))
                continue

            return finish(
                TerminationReason.COMPLETED,
                verified_output,
                "Completion criteria satisfied",
            )
