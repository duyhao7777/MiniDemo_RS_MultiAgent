"""Completion criteria: objective code verification plus reflection feedback."""

from __future__ import annotations

from langchain_core.messages import HumanMessage

from ..schemas import VerifyFn


def run_verify(verify: VerifyFn) -> tuple[bool, str]:
    """Run the task verifier; any verifier exception counts as a failed check."""
    try:
        passed, detail = verify()
        return bool(passed), str(detail)
    except Exception as exc:
        return False, f"Verifier raised: {exc}"


def completion_feedback(detail: str) -> HumanMessage:
    """Feed a failed verification back into context so the agent can reflect and fix it."""
    return HumanMessage(
        content=(
            '<completion_check passed="false">\n'
            f"{detail}\n"
            "</completion_check>\n"
            "Nhiệm vụ CHƯA đạt tiêu chí hoàn thành. Hãy kiểm tra lại bằng tool, "
            "sửa lỗi và tiếp tục cho đến khi đạt."
        )
    )
