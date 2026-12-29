"""Completion criteria: objective code verification plus reflection feedback."""
from __future__ import annotations

from domain_specific_agent.memory import Message
from domain_specific_agent.schemas import VerifyFn


def run_verify(verify: VerifyFn) -> tuple[bool, str]:
    """Run the task verifier; any exception counts as a failed completion check."""
    try:
        passed, detail = verify()
        return passed, detail
    except Exception as exc:
        return False, f"Verifier raised: {exc}"


def completion_feedback(detail: str) -> Message:
    """Feed failed verification details back into memory for reflection."""
    return Message(
        role="user",
        content=(
            '<completion_check passed="false">\n'
            f"{detail}\n"
            "</completion_check>\n"
            "Task has NOT passed objective completion verification. Re-check via tools and fix."
        ),
    )
