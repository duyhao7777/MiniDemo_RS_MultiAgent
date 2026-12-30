"""Termination policy for bounded Responder grounding self-repair loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..config import Config
from ..schemas import TerminationReason


@dataclass(frozen=True)
class StopSignal:
    reason: TerminationReason
    detail: str


class TerminationPolicy:
    """Track loop steps, tokens, and grounding verify failures; decide when to stop."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.steps = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.verify_failures = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def record_usage(self, message: Any) -> None:
        usage = getattr(message, "usage_metadata", None) or {}
        if not isinstance(usage, dict):
            return
        self.input_tokens += int(usage.get("input_tokens", 0) or 0)
        self.output_tokens += int(usage.get("output_tokens", 0) or 0)

    def begin_step(self) -> StopSignal | None:
        if self.total_tokens >= self.config.max_tokens:
            return StopSignal(
                TerminationReason.BUDGET_EXHAUSTED,
                f"Token budget exhausted ({self.total_tokens}/{self.config.max_tokens})",
            )
        if self.steps >= self.config.max_steps:
            return StopSignal(
                TerminationReason.MAX_STEPS,
                f"Reached max_steps limit ({self.config.max_steps})",
            )
        self.steps += 1
        return None

    def record_verify_failure(self, detail: str) -> StopSignal | None:
        self.verify_failures += 1
        if self.verify_failures >= self.config.max_verify_failures:
            return StopSignal(
                TerminationReason.STUCK,
                f"Grounding verification failed {self.verify_failures} times: {detail}",
            )
        return None
