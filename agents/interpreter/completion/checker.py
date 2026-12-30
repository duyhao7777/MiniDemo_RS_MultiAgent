"""Completion verification (objective code checks) and post-LLM rules for Interpreter."""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage

from ..guardrails import dedupe_strings
from ..schemas import (
    FeedbackSignal,
    InterpretedRequest,
    InterpreterInput,
    LanguageCode,
    RoutingHint,
)

logger = logging.getLogger(__name__)

DEFAULT_ROUTING_BY_INTENT: dict[str, list[RoutingHint]] = {
    "recommend": ["user_agent", "item_agent"],
    "compare": ["item_agent", "domain_agent", "tools"],
    "ask_detail": ["item_agent"],
    "feedback": ["feedback_agent"],
    "clarify": ["user_agent"],
    "chitchat": [],
    "out_of_scope": [],
}

DEFAULT_CLARIFY_QUESTION: dict[LanguageCode, str] = {
    "vi": "Bạn đang tìm loại sản phẩm nào và có yêu cầu gì về ngân sách hoặc tính năng không?",
    "en": "What type of product are you looking for, and do you have a budget or key requirements in mind?",
}


def _known_item_ids(inp: InterpreterInput) -> set[str]:
    known: set[str] = set()
    for item in inp.last_recommended_items:
        for key in ("item_id", "product_id", "id"):
            val = item.get(key)
            if val is not None and str(val).strip():
                known.add(str(val).strip())
    return known


def verify_interpreted_request(
    result: InterpretedRequest,
    inp: InterpreterInput,
) -> tuple[bool, str]:
    """Objective completion checks on raw LLM output before sanitization.

    Checks only issues that genuinely benefit from LLM self-correction (reflection),
    such as hallucinated item references not present in ``last_recommended_items``.
    """
    issues: list[str] = []

    known_ids = _known_item_ids(inp)
    if known_ids:
        bad_refs = [
            rid for rid in result.references.resolved_item_ids if rid not in known_ids
        ]
        if bad_refs:
            issues.append(
                f"resolved_item_ids chứa ID không có trong last_recommended_items: {bad_refs}. "
                f"Chỉ được chọn trong: {sorted(known_ids)}."
            )
        if result.feedback_signal is not None:
            bad_fb = [
                tid
                for tid in result.feedback_signal.target_item_ids
                if tid not in known_ids
            ]
            if bad_fb:
                issues.append(
                    f"feedback_signal.target_item_ids chứa ID lạ: {bad_fb}. "
                    f"Chỉ được chọn trong: {sorted(known_ids)}."
                )

    if issues:
        return False, " ".join(issues)
    return True, "Kết quả InterpretedRequest hợp lệ và không tham chiếu ID ngoài danh sách."


def completion_feedback(detail: str) -> HumanMessage:
    """Build reflection feedback message matching agents/item/completion convention."""
    return HumanMessage(
        content=(
            f'<completion_check passed="false">\n{detail}\n</completion_check>\n'
            "Hãy sửa lại JSON `InterpretedRequest` cho đúng các ràng buộc trên."
        )
    )


def apply_post_llm_rules(
    result: InterpretedRequest,
    inp: InterpreterInput,
) -> InterpretedRequest:
    """Apply deterministic G1-G8 sanitization guardrails AFTER LLM output."""
    domain = inp.domain_context
    raw_query = inp.user_message.strip()

    # G1: Preserve unmodified raw_query
    result.raw_query = raw_query

    # G2: Ensure rewritten_query / search_query consistency by intent
    if not result.rewritten_query.strip():
        result.rewritten_query = raw_query

    if result.intent in ("recommend", "compare", "ask_detail"):
        if not result.search_query.strip():
            result.search_query = raw_query
    elif result.intent in ("chitchat", "out_of_scope", "clarify"):
        result.search_query = ""

    # G3: Clamp confidence to [0.0, 1.0]
    result.confidence = max(0.0, min(1.0, float(result.confidence)))

    # G4: Sanitize filters (top_k, rating, price bounds, currency, dedupe)
    filters = result.filters
    if filters.top_k is not None:
        filters.top_k = max(1, min(domain.max_top_k, int(filters.top_k)))
    elif result.intent == "recommend":
        filters.top_k = domain.default_top_k

    if filters.min_rating is not None:
        filters.min_rating = max(0.0, min(5.0, float(filters.min_rating)))

    if filters.price_min is not None and filters.price_min < 0:
        filters.price_min = 0.0
    if filters.price_max is not None and filters.price_max < 0:
        filters.price_max = None
    if (
        filters.price_min is not None
        and filters.price_max is not None
        and filters.price_min > filters.price_max
    ):
        logger.info(
            "Swapping inverted price bounds (%s > %s)",
            filters.price_min,
            filters.price_max,
        )
        filters.price_min, filters.price_max = filters.price_max, filters.price_min

    if (filters.price_min is not None or filters.price_max is not None) and not filters.currency:
        filters.currency = domain.default_currency

    filters.include_features = dedupe_strings(filters.include_features)
    filters.exclude_features = dedupe_strings(filters.exclude_features)

    # G5: Guarantee feedback_signal exists for feedback intent
    if result.intent == "feedback" and result.feedback_signal is None:
        result.feedback_signal = FeedbackSignal(
            sentiment="neutral",
            target_item_ids=list(result.references.resolved_item_ids),
            target_item_names=list(result.references.resolved_item_names),
            reason=raw_query,
            action_hint="update_profile",
        )

    # G6: Sync clarification flag and questions (max 3)
    result.clarifying_questions = dedupe_strings(result.clarifying_questions)[:3]
    if result.intent == "clarify":
        result.needs_clarification = True
    if result.needs_clarification and not result.clarifying_questions:
        result.clarifying_questions = [DEFAULT_CLARIFY_QUESTION[result.language]]

    # G7: Deduplicate & strip invalid reference IDs against last_recommended_items
    result.references.resolved_item_ids = dedupe_strings(
        result.references.resolved_item_ids
    )
    result.references.resolved_item_names = dedupe_strings(
        result.references.resolved_item_names
    )
    known_ids = _known_item_ids(inp)
    if known_ids:
        result.references.resolved_item_ids = [
            rid for rid in result.references.resolved_item_ids if rid in known_ids
        ]
        if result.feedback_signal is not None:
            result.feedback_signal.target_item_ids = [
                tid for tid in result.feedback_signal.target_item_ids if tid in known_ids
            ]

    # G8: Fill default routing_hints if missing, deduplicate otherwise
    if not result.routing_hints:
        result.routing_hints = list(DEFAULT_ROUTING_BY_INTENT.get(result.intent, []))
    else:
        seen_hints: set[RoutingHint] = set()
        deduped_hints: list[RoutingHint] = []
        for hint in result.routing_hints:
            if hint not in seen_hints:
                seen_hints.add(hint)
                deduped_hints.append(hint)
        result.routing_hints = deduped_hints

    return result
