"""Completion verification (grounding G1-G4) and reflection feedback for Responder."""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage

from ..guardrails import dedupe_strings, default_followups
from ..schemas import (
    DraftedResponse,
    RecommendedItem,
    ResponderInput,
    ResponderOutput,
    ResponseMode,
)

logger = logging.getLogger(__name__)


def extract_mentioned_item_ids(raw_text: str, items: list[RecommendedItem]) -> list[str]:
    """Identify valid item IDs mentioned in plain-text LLM output."""
    lowered = raw_text.lower()
    return [
        item.item_id
        for item in items
        if item.item_id in raw_text or item.title.lower() in lowered
    ]


def verify_grounding(
    draft: DraftedResponse,
    inp: ResponderInput,
    mode: ResponseMode,
) -> ResponderOutput:
    """Verify LLM-referenced item IDs against Manager's verified items (G1-G4)."""
    item_map = {item.item_id: item for item in inp.recommended_items}

    requested_ids = dedupe_strings(draft.referenced_item_ids)
    valid_ids = [item_id for item_id in requested_ids if item_id in item_map]
    ungrounded_ids = [item_id for item_id in requested_ids if item_id not in item_map]
    if ungrounded_ids:
        logger.warning("Responder referenced unknown item IDs: %s", ungrounded_ids)

    if valid_ids:
        display_items = [item_map[item_id] for item_id in valid_ids]
    elif mode in ("recommendation", "comparison", "detail") and inp.recommended_items:
        display_items = list(inp.recommended_items)
    else:
        display_items = []

    followups = dedupe_strings(draft.suggested_followups)[:3]
    if not followups:
        followups = default_followups(mode, inp.language)

    return ResponderOutput(
        message=draft.message.strip(),
        mode=mode,
        language=inp.language,
        referenced_item_ids=valid_ids,
        display_items=display_items,
        suggested_followups=followups,
        grounding_verified=len(ungrounded_ids) == 0,
        ungrounded_item_ids=ungrounded_ids,
    )


def check_response_completion(
    output: ResponderOutput,
    inp: ResponderInput,
) -> tuple[bool, str]:
    """Objective completion check used by ResponderHarness reflection loop."""
    if not output.message.strip():
        return False, "Trường message đang rỗng. Hãy viết câu trả lời hoàn chỉnh cho người dùng."

    if not output.grounding_verified:
        valid_ids = [item.item_id for item in inp.recommended_items]
        return (
            False,
            f"Bạn đã nhắc đến ID không có trong dữ liệu đã kiểm chứng: {output.ungrounded_item_ids}. "
            f"Chỉ được phép dùng các item_id sau: {valid_ids}. "
            "Hãy loại bỏ mọi thông tin/ID bịa và viết lại câu trả lời.",
        )

    return True, "Câu trả lời hợp lệ và đã xác minh grounding 100%."


def completion_feedback(detail: str) -> HumanMessage:
    """Build reflection feedback message matching agents/item/completion convention."""
    return HumanMessage(
        content=(
            f'<completion_check passed="false">\n{detail}\n</completion_check>\n'
            "Hãy sửa lại JSON `DraftedResponse` đúng hoàn toàn với dữ liệu trong `<verified_data>`."
        )
    )
