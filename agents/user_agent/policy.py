"""Execution termination reasons and bounded-loop policy for the User Agent."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional


class TerminationReason(str, Enum):
    """Reason why a User Agent execution terminated."""

    COMPLETED = "completed"
    MAX_STEPS = "max_steps"
    BUDGET_EXHAUSTED = "budget_exhausted"
    LOOP_DETECTED = "loop_detected"
    FALLBACK_OFFLINE = "fallback_offline"
    ERROR = "error"


@dataclass(frozen=True)
class StopSignal:
    """Signal returned by `ExecutionPolicy` when an execution limit is reached."""

    reason: TerminationReason
    detail: str


class ExecutionPolicy:
    """Tracks steps, tool calls, repeated tool loops, and token usage."""

    def __init__(
        self,
        *,
        max_steps: int = 6,
        max_tool_calls: int = 12,
        max_repeated_tool_calls: int = 3,
        max_tokens: int = 60_000,
    ) -> None:
        self.max_steps = max(1, int(max_steps))
        self.max_tool_calls = max(1, int(max_tool_calls))
        self.max_repeated_tool_calls = max(1, int(max_repeated_tool_calls))
        self.max_tokens = max(1, int(max_tokens))

        self.steps: int = 0
        self.tool_calls: int = 0
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self._call_counts: Counter[str] = Counter()

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def token_usage(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }

    def record_usage(self, message: Any) -> None:
        """Accumulate token usage from a LangChain AIMessage if metadata is present."""
        if message is None:
            return

        usage = getattr(message, "usage_metadata", None)
        if isinstance(usage, dict) and (
            "input_tokens" in usage or "output_tokens" in usage or "total_tokens" in usage
        ):
            in_tok = int(usage.get("input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)
            total_tok = int(usage.get("total_tokens") or 0)
            if in_tok == 0 and out_tok == 0 and total_tok > 0:
                self.output_tokens += total_tok
            else:
                self.input_tokens += in_tok
                self.output_tokens += out_tok
            return

        resp_meta = getattr(message, "response_metadata", None)
        if isinstance(resp_meta, dict):
            token_usage = resp_meta.get("token_usage")
            if isinstance(token_usage, dict):
                self.input_tokens += int(token_usage.get("prompt_tokens") or 0)
                self.output_tokens += int(token_usage.get("completion_tokens") or 0)

    def check_budget(self) -> Optional[StopSignal]:
        """Check whether accumulated token consumption exceeded `max_tokens`."""
        if self.total_tokens >= self.max_tokens:
            return StopSignal(
                TerminationReason.BUDGET_EXHAUSTED,
                f"Token budget exhausted ({self.total_tokens} >= {self.max_tokens}).",
            )
        return None

    def begin_step(self) -> Optional[StopSignal]:
        """Validate step and token limits before starting a new decision step."""
        budget_stop = self.check_budget()
        if budget_stop is not None:
            return budget_stop

        if self.steps >= self.max_steps:
            return StopSignal(
                TerminationReason.MAX_STEPS,
                f"Reached max_steps limit ({self.max_steps}).",
            )

        self.steps += 1
        return None

    def register_tool_call(self, name: str, args: Optional[dict[str, Any]] = None) -> Optional[StopSignal]:
        """Validate tool-call budget and repeated-call loop threshold before invoking a tool."""
        budget_stop = self.check_budget()
        if budget_stop is not None:
            return budget_stop

        if self.tool_calls >= self.max_tool_calls:
            return StopSignal(
                TerminationReason.BUDGET_EXHAUSTED,
                f"Exceeded max_tool_calls limit ({self.max_tool_calls}).",
            )

        canonical_args = json.dumps(
            args or {},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        signature = f"{name}:{canonical_args}"
        self._call_counts[signature] += 1
        count = self._call_counts[signature]

        if count > self.max_repeated_tool_calls:
            return StopSignal(
                TerminationReason.LOOP_DETECTED,
                f"Detected repeated tool call ({count}x > {self.max_repeated_tool_calls}) for '{name}'.",
            )

        self.tool_calls += 1
        return None
