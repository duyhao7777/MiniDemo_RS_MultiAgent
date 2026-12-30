"""High-level InterpreterAgent facade matching agents/item/agent.py conventions."""

from __future__ import annotations

from typing import Any, Optional

from .completion import apply_post_llm_rules
from .config import Config
from .guardrails import Guardrails, check_pre_llm_rules, detect_language
from .harness import InterpreterHarness, build_fallback_request
from .model import build_model
from .schemas import DomainContext, InterpretedRequest, InterpreterInput, InterpreterResult


class InterpreterAgent:
    """Facade wrapping InterpreterHarness (Model + Guardrails + Memory + Completion + Tracing)."""

    def __init__(
        self,
        llm: Any | None = None,
        *,
        config: Config | None = None,
        default_domain: Optional[DomainContext] = None,
        guardrails: Guardrails | None = None,
        history_window: Optional[int] = None,
        structured_method: Optional[str] = None,
    ) -> None:
        self.config = config or Config()
        self.llm = llm
        self.default_domain = default_domain or DomainContext()
        self.history_window = (
            history_window if history_window is not None else self.config.history_window
        )
        self.structured_method = structured_method or self.config.structured_method
        self.guardrails = guardrails or Guardrails()
        self._harness: Optional[InterpreterHarness] = (
            self._make_harness(llm) if llm is not None else None
        )

    def _make_harness(self, model: Any) -> InterpreterHarness:
        return InterpreterHarness(
            model=model,
            config=self.config,
            guardrails=self.guardrails,
            history_window=self.history_window,
            structured_method=self.structured_method,
        )

    @classmethod
    def from_env(
        cls,
        *,
        default_domain: Optional[DomainContext] = None,
        history_window: int = 6,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        reasoning_effort: Optional[str] = None,
        echo_trace: bool = False,
        enable_trace: bool = True,
    ) -> "InterpreterAgent":
        """Instantiate InterpreterAgent from environment variables (.env)."""
        base = Config()
        cfg = Config(
            provider=base.provider,
            model=model or base.model,
            api_key=base.api_key,
            base_url=base.base_url,
            temperature=temperature if temperature is not None else base.temperature,
            reasoning_effort=(
                reasoning_effort if reasoning_effort is not None else base.reasoning_effort
            ),
            timeout_s=base.timeout_s,
            max_retries=base.max_retries,
            history_window=history_window,
            echo_trace=echo_trace,
            enable_trace=enable_trace,
        )
        llm = build_model(cfg)
        return cls(
            llm=llm,
            config=cfg,
            default_domain=default_domain,
            history_window=history_window,
        )

    def _get_harness(self) -> InterpreterHarness:
        if self._harness is None:
            if self.llm is None:
                self.llm = build_model(self.config)
            self._harness = self._make_harness(self.llm)
        return self._harness

    def _sanitize_result(
        self,
        result: InterpretedRequest,
        inp: InterpreterInput,
    ) -> InterpretedRequest:
        return apply_post_llm_rules(result, inp)

    def _build_fallback(self, inp: InterpreterInput, reason: str) -> InterpretedRequest:
        return build_fallback_request(inp, reason)

    def run_with_trace(self, inp: InterpreterInput) -> InterpreterResult:
        """Execute full Agent Harness and return ``InterpreterResult(run, request)``."""
        # Fast-path before even initializing an LLM client (works with no API key)
        short = check_pre_llm_rules(inp)
        if short is not None:
            return InterpreterHarness(
                model=self.llm,
                config=self.config,
                guardrails=self.guardrails,
                history_window=self.history_window,
                structured_method=self.structured_method,
            ).run(inp)
        return self._get_harness().run(inp)

    def run(self, inp: InterpreterInput) -> InterpretedRequest:
        """Interpret a validated InterpreterInput and return InterpretedRequest."""
        return self.run_with_trace(inp).request

    def interpret(
        self,
        user_message: str,
        *,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        chat_history: Optional[list[Any]] = None,
        last_recommended_items: Optional[list[dict[str, Any]]] = None,
        domain_context: Optional[DomainContext] = None,
    ) -> InterpretedRequest:
        """Convenience wrapper returning ``InterpretedRequest``."""
        inp = InterpreterInput(
            user_message=user_message,
            user_id=user_id,
            session_id=session_id,
            chat_history=chat_history or [],
            last_recommended_items=last_recommended_items or [],
            domain_context=domain_context or self.default_domain,
        )
        return self.run(inp)

    def interpret_with_trace(
        self,
        user_message: str,
        *,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        chat_history: Optional[list[Any]] = None,
        last_recommended_items: Optional[list[dict[str, Any]]] = None,
        domain_context: Optional[DomainContext] = None,
    ) -> InterpreterResult:
        """Convenience wrapper returning full ``InterpreterResult(run, request)``."""
        inp = InterpreterInput(
            user_message=user_message,
            user_id=user_id,
            session_id=session_id,
            chat_history=chat_history or [],
            last_recommended_items=last_recommended_items or [],
            domain_context=domain_context or self.default_domain,
        )
        return self.run_with_trace(inp)


__all__ = ["InterpreterAgent", "detect_language"]
