"""Termination: stop conditions for the agent loop (steps, budget, loops, stuck)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from typing import Any

from domain_specific_agent.config import Config
from domain_specific_agent.schemas import TerminationReason


@dataclass(frozen=True)
class StopSignal:
    reason: TerminationReason
    detail: str


class TerminationPolicy:
    """Track steps, tool calls, LLM calls, and verify failures; decide when to stop."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.steps = 0
        self.tool_calls = 0
        self.llm_calls = 0
        self.verify_failures = 0
        self._call_counts: Counter[str] = Counter()

    def begin_step(self) -> StopSignal | None:
        """Call before starting a new loop step."""
        if self.steps >= self.config.max_steps:
            return StopSignal(
                TerminationReason.MAX_STEPS,
                f"Reached the {self.config.max_steps}-step limit",
            )
        self.steps += 1
        return None

    def register_llm_call(self) -> StopSignal | None:
        """Enforce bounded LLM call budget (default max 2 calls per request)."""
        if self.llm_calls >= self.config.max_llm_calls:
            return StopSignal(
                TerminationReason.BUDGET_EXHAUSTED,
                f"Exceeded the {self.config.max_llm_calls} LLM-call budget",
            )
        self.llm_calls += 1
        return None

    def register_tool_call(self, name: str, args: dict[str, Any]) -> StopSignal | None:
        """Call before executing each tool call: check budget and repeated calls."""
        if self.tool_calls >= self.config.max_tool_calls:
            return StopSignal(
                TerminationReason.BUDGET_EXHAUSTED,
                f"Exceeded the {self.config.max_tool_calls} tool-call limit",
            )
        self.tool_calls += 1

        signature = (
            f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)}"
        )
        self._call_counts[signature] += 1
        count = self._call_counts[signature]
        if count > self.config.max_repeated_tool_calls:
            return StopSignal(
                TerminationReason.LOOP_DETECTED,
                f"Repeated tool call {count} times: {name}",
            )
        return None

    def record_verify_failure(self, detail: str) -> StopSignal | None:
        """Call when completion check fails; too many failures means stuck."""
        self.verify_failures += 1
        if self.verify_failures >= self.config.max_verify_failures:
            return StopSignal(
                TerminationReason.STUCK,
                f"Completion criteria still failing after {self.verify_failures} checks: {detail}",
            )
        return None
