"""High-level ResponderAgent facade matching agents/item/agent.py conventions."""

from __future__ import annotations

from typing import Any, Optional

from .completion import verify_grounding
from .config import Config
from .guardrails import (
    Guardrails,
    build_deterministic_output,
    default_followups,
    determine_mode,
)
from .harness import ResponderHarness
from .model import build_model
from .schemas import (
    DraftedResponse,
    LanguageCode,
    RecommendedItem,
    ResponderInput,
    ResponderOutput,
    ResponderResult,
    ResponseMode,
)


class ResponderAgent:
    """Facade wrapping ResponderHarness (Model + Guardrails + Grounding Loop + Tracing)."""

    def __init__(
        self,
        llm: Any | None = None,
        *,
        config: Config | None = None,
        guardrails: Guardrails | None = None,
        history_window: Optional[int] = None,
        structured_method: Optional[str] = None,
        use_llm_for_simple_modes: bool = False,
    ) -> None:
        self.config = config or Config()
        self.llm = llm
        self.history_window = (
            history_window if history_window is not None else self.config.history_window
        )
        self.structured_method = structured_method or self.config.structured_method
        self.use_llm_for_simple_modes = use_llm_for_simple_modes
        self.guardrails = guardrails or Guardrails(
            use_llm_for_simple_modes=use_llm_for_simple_modes
        )
        self._harness: Optional[ResponderHarness] = (
            self._make_harness(llm) if llm is not None else None
        )

    def _make_harness(self, model: Any) -> ResponderHarness:
        return ResponderHarness(
            model=model,
            config=self.config,
            guardrails=self.guardrails,
            history_window=self.history_window,
            structured_method=self.structured_method,
            use_llm_for_simple_modes=self.use_llm_for_simple_modes,
        )

    @classmethod
    def from_env(
        cls,
        *,
        history_window: int = 4,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        reasoning_effort: Optional[str] = None,
        use_llm_for_simple_modes: bool = False,
        echo_trace: bool = False,
        enable_trace: bool = True,
    ) -> "ResponderAgent":
        """Instantiate ResponderAgent from environment variables (.env)."""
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
            use_llm_for_simple_modes=use_llm_for_simple_modes,
            echo_trace=echo_trace,
            enable_trace=enable_trace,
        )
        llm = build_model(cfg)
        return cls(
            llm=llm,
            config=cfg,
            history_window=history_window,
            use_llm_for_simple_modes=use_llm_for_simple_modes,
        )

    def _get_harness(self) -> ResponderHarness:
        if self._harness is None:
            if self.llm is None:
                self.llm = build_model(self.config)
            self._harness = self._make_harness(self.llm)
        return self._harness

    def _determine_mode(self, inp: ResponderInput) -> ResponseMode:
        return determine_mode(inp)

    def _default_followups(self, mode: ResponseMode, lang: LanguageCode) -> list[str]:
        return default_followups(mode, lang)

    def _build_deterministic_output(
        self,
        inp: ResponderInput,
        mode: ResponseMode,
        *,
        used_fallback: bool = False,
        fallback_reason: Optional[str] = None,
    ) -> ResponderOutput:
        return build_deterministic_output(
            inp, mode, used_fallback=used_fallback, fallback_reason=fallback_reason
        )

    def _verify_grounding(
        self, draft: DraftedResponse, inp: ResponderInput, mode: ResponseMode
    ) -> ResponderOutput:
        return verify_grounding(draft, inp, mode)

    def run_with_trace(self, inp: ResponderInput) -> ResponderResult:
        """Execute full Agent Harness and return ``ResponderResult(run, output)``."""
        decision = self.guardrails.check(inp)
        if not decision.allowed and decision.short_circuit is not None:
            return ResponderHarness(
                model=self.llm,
                config=self.config,
                guardrails=self.guardrails,
                history_window=self.history_window,
                structured_method=self.structured_method,
                use_llm_for_simple_modes=self.use_llm_for_simple_modes,
            ).run(inp)
        return self._get_harness().run(inp)

    def run(self, inp: ResponderInput) -> ResponderOutput:
        """Synthesize a ResponderInput into a grounded ResponderOutput."""
        return self.run_with_trace(inp).output

    def respond(
        self,
        *,
        user_query: str,
        intent: str = "recommend",
        language: LanguageCode = "vi",
        recommended_items: Optional[list[RecommendedItem | dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> ResponderOutput:
        parsed_items = [
            item if isinstance(item, RecommendedItem) else RecommendedItem.model_validate(item)
            for item in (recommended_items or [])
        ]
        inp = ResponderInput(
            user_query=user_query,
            intent=intent,
            language=language,
            recommended_items=parsed_items,
            **kwargs,
        )
        return self.run(inp)

    def respond_with_trace(
        self,
        *,
        user_query: str,
        intent: str = "recommend",
        language: LanguageCode = "vi",
        recommended_items: Optional[list[RecommendedItem | dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> ResponderResult:
        parsed_items = [
            item if isinstance(item, RecommendedItem) else RecommendedItem.model_validate(item)
            for item in (recommended_items or [])
        ]
        inp = ResponderInput(
            user_query=user_query,
            intent=intent,
            language=language,
            recommended_items=parsed_items,
            **kwargs,
        )
        return self.run_with_trace(inp)
