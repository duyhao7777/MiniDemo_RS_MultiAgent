"""Guardrails: tool allowlist and optional human approval before execution."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GuardrailDecision:
    """Outcome of a guardrail check: allow, deny, or stop for human approval."""

    allowed: bool
    reason: str = ""
    needs_approval: bool = False


class Guardrails:
    """Check the tool allowlist and optional approval callback before each tool call."""

    def __init__(
        self,
        allowed_tools: Iterable[str],
        approval_required: Iterable[str] = (),
        approver: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> None:
        if approver is not None and not callable(approver):
            raise TypeError("approver must be callable or None")
        self.allowed_tools = frozenset(allowed_tools)
        self.approval_required = frozenset(approval_required)
        self.approver = approver

    def check(self, tool_name: str, args: dict[str, Any]) -> GuardrailDecision:
        """Return allow, deny, or needs-human-approval for one tool call."""
        if tool_name not in self.allowed_tools:
            return GuardrailDecision(False, f"Tool '{tool_name}' is not in the allowlist")

        if tool_name not in self.approval_required:
            return GuardrailDecision(True)

        if self.approver is None:
            return GuardrailDecision(
                False,
                f"Tool '{tool_name}' requires human approval but no approver is configured",
                needs_approval=True,
            )

        try:
            approved = bool(self.approver(tool_name, args))
        except Exception as exc:
            # Fail closed: a broken approver must stop the run for a human, not
            # look like an ordinary tool denial that the model can retry.
            return GuardrailDecision(
                False,
                f"Approver failed for tool '{tool_name}': {exc}",
                needs_approval=True,
            )
        if not approved:
            return GuardrailDecision(False, f"User denied tool '{tool_name}'")
        return GuardrailDecision(True)
