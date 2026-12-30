"""Guardrails: mode routing (R1-R9), zero-LLM templates, fallback renderer, transient check."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..schemas import (
    LanguageCode,
    RecommendedItem,
    ResponderInput,
    ResponderOutput,
    ResponseMode,
)

RETRIEVAL_INTENTS: frozenset[str] = frozenset({"recommend", "compare", "ask_detail"})
SIMPLE_ZERO_LLM_MODES: frozenset[ResponseMode] = frozenset(
    {"error", "clarification", "no_results"}
)

TRANSIENT_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
TRANSIENT_ERROR_MARKERS: tuple[str, ...] = (
    "503",
    "429",
    "502",
    "504",
    "service unavailable",
    "rate limit",
    "timed out",
    "timeout",
    "overloaded",
    "connection error",
)


@dataclass(frozen=True)
class GuardrailDecision:
    """Outcome of a pre-LLM guardrail check (mirrors agents/item/guardrails)."""

    allowed: bool
    mode: ResponseMode
    reason: str = ""
    short_circuit: Optional[ResponderOutput] = None


def is_transient_error(exc: Exception) -> bool:
    """Return True for server overload/timeout/rate-limit errors where raw retry wastes time."""
    status_code = getattr(exc, "status_code", None)
    if status_code in TRANSIENT_STATUS_CODES:
        return True
    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("timeout", "ratelimit", "connection", "internalserver")):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in TRANSIENT_ERROR_MARKERS)


def dedupe_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in values:
        text = str(raw).strip()
        if not text:
            continue
        if text not in seen:
            seen.add(text)
            result.append(text)
    return result


def format_price(item: RecommendedItem) -> Optional[str]:
    if item.price is None:
        return None
    currency = f" {item.currency}" if item.currency else ""
    if item.currency == "VND":
        return f"{int(round(item.price)):,} VND"
    if float(item.price).is_integer():
        return f"{int(item.price)}{currency}"
    return f"{item.price:.2f}{currency}"


def determine_mode(inp: ResponderInput) -> ResponseMode:
    """Select response mode deterministically (R1-R9)."""
    if inp.error_message:
        return "error"

    intent = (inp.intent or "recommend").strip().lower()
    if intent == "clarify" or (inp.clarifying_questions and not inp.recommended_items):
        return "clarification"
    if intent == "feedback":
        return "feedback_ack"
    if intent == "chitchat":
        return "chitchat"
    if intent == "out_of_scope":
        return "out_of_scope"
    if intent in RETRIEVAL_INTENTS and not inp.recommended_items:
        if inp.search_summary or inp.domain_notes or inp.tool_outputs:
            return "detail" if intent == "ask_detail" else "recommendation"
        return "no_results"
    if intent == "compare":
        return "comparison"
    if intent == "ask_detail":
        return "detail"
    return "recommendation"


def default_followups(mode: ResponseMode, lang: LanguageCode) -> list[str]:
    if lang == "en":
        mapping: dict[ResponseMode, list[str]] = {
            "recommendation": [
                "Compare the top 2 options",
                "Show more budget-friendly alternatives",
                "Tell me more details about item #1",
            ],
            "comparison": [
                "Which option fits a lower budget best?",
                "Show more details about the top-rated option",
            ],
            "detail": [
                "Suggest similar alternatives",
                "Compare this with another option",
            ],
            "feedback_ack": ["Show new recommendations with this preference"],
            "clarification": [],
            "chitchat": ["Recommend popular products", "Help me choose based on my budget"],
            "out_of_scope": ["Show me popular products in this catalog"],
            "no_results": [
                "Relax the price limit and search again",
                "Remove some strict feature filters",
            ],
            "error": ["Try searching again"],
        }
        return mapping.get(mode, [])

    mapping_vi: dict[ResponseMode, list[str]] = {
        "recommendation": [
            "So sánh 2 sản phẩm đầu tiên giúp mình",
            "Tìm thêm lựa chọn có giá mềm hơn",
            "Xem chi tiết hơn về sản phẩm số 1",
        ],
        "comparison": [
            "Lựa chọn nào phù hợp nếu mình ưu tiên giá tốt?",
            "Xem chi tiết hơn sản phẩm được đánh giá cao nhất",
        ],
        "detail": [
            "Gợi ý thêm sản phẩm tương tự",
            "So sánh sản phẩm này với lựa chọn khác",
        ],
        "feedback_ack": ["Gợi ý lại các sản phẩm khác phù hợp hơn với mình"],
        "clarification": [],
        "chitchat": [
            "Gợi ý cho mình vài sản phẩm nổi bật",
            "Tư vấn giúp mình theo mức ngân sách",
        ],
        "out_of_scope": ["Gợi ý các sản phẩm phổ biến hiện có"],
        "no_results": [
            "Nới rộng mức giá và tìm lại",
            "Bớt một số tiêu chí lọc rồi gợi ý lại",
        ],
        "error": ["Thử tìm lại giúp mình"],
    }
    return mapping_vi.get(mode, [])


def build_deterministic_output(
    inp: ResponderInput,
    mode: ResponseMode,
    *,
    used_fallback: bool = False,
    fallback_reason: Optional[str] = None,
) -> ResponderOutput:
    """Build a safe, strictly grounded response without calling an LLM."""
    lang = inp.language

    if mode == "error":
        msg = (
            "Xin lỗi, hệ thống đang gặp trục trặc tạm thời khi xử lý yêu cầu của bạn. "
            "Bạn vui lòng thử lại sau một chút nhé."
            if lang == "vi"
            else "Sorry, I ran into a temporary issue while processing your request. Please try again in a moment."
        )
        return ResponderOutput(
            message=msg,
            mode="error",
            language=lang,
            suggested_followups=default_followups("error", lang),
            used_fallback=used_fallback,
            fallback_reason=fallback_reason or inp.error_message,
        )

    if mode == "clarification":
        questions = dedupe_strings(inp.clarifying_questions)
        if not questions:
            questions = [
                (
                    "Bạn đang tìm loại sản phẩm nào và có yêu cầu gì về ngân sách hoặc tính năng không?"
                    if lang == "vi"
                    else "What type of product are you looking for, and do you have a budget or key requirements?"
                )
            ]
        header = (
            "Để gợi ý chính xác hơn, bạn cho mình hỏi thêm nhé:"
            if lang == "vi"
            else "To give you better recommendations, could you clarify a bit more?"
        )
        bullet_lines = "\n".join(f"- {q}" for q in questions[:3])
        return ResponderOutput(
            message=f"{header}\n{bullet_lines}",
            mode="clarification",
            language=lang,
            suggested_followups=[],
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
        )

    if mode == "no_results":
        msg = (
            "Hiện mình chưa tìm thấy sản phẩm phù hợp với tất cả các tiêu chí bạn nêu.\n"
            "Bạn có thể thử:\n"
            "- Nới rộng khoảng giá hoặc bỏ bớt tiêu chí quá hẹp.\n"
            "- Thử mô tả bằng từ khóa chung hơn."
            if lang == "vi"
            else "I couldn't find any products matching all of your current criteria.\n"
            "You could try:\n"
            "- Expanding the price range or relaxing a strict filter.\n"
            "- Using slightly broader keywords."
        )
        return ResponderOutput(
            message=msg,
            mode="no_results",
            language=lang,
            suggested_followups=default_followups("no_results", lang),
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
        )

    if mode == "feedback_ack":
        summary = inp.feedback_summary or ""
        if lang == "vi":
            msg = (
                f"Cảm ơn bạn đã phản hồi! Mình đã ghi nhận: {summary}"
                if summary
                else "Cảm ơn bạn đã phản hồi! Mình đã ghi nhận sở thích này của bạn."
            )
        else:
            msg = (
                f"Thanks for the feedback! I've noted: {summary}"
                if summary
                else "Thanks for the feedback! I've noted your preference."
            )
        return ResponderOutput(
            message=msg,
            mode="feedback_ack",
            language=lang,
            suggested_followups=default_followups("feedback_ack", lang),
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
        )

    lines: list[str] = []
    if inp.recommended_items:
        header = (
            "Dưới đây là các sản phẩm phù hợp với yêu cầu của bạn:"
            if lang == "vi"
            else "Here are the products that match your request:"
        )
        lines.append(header)
        for idx, item in enumerate(inp.recommended_items, start=1):
            details: list[str] = []
            if item.brand:
                details.append(item.brand)
            price_str = format_price(item)
            if price_str:
                details.append(price_str)
            if item.rating is not None:
                rating_txt = f"{item.rating:.1f}/5"
                if item.review_count is not None:
                    rating_txt += f" ({item.review_count} reviews)"
                details.append(rating_txt)
            meta = f" — {', '.join(details)}" if details else ""
            lines.append(f"{idx}. **{item.title}**{meta}")
            if item.reason:
                reason_label = "Lý do" if lang == "vi" else "Why"
                lines.append(f"   - {reason_label}: {item.reason}")
            elif item.evidence:
                evidence_label = "Điểm nổi bật" if lang == "vi" else "Highlights"
                lines.append(f"   - {evidence_label}: {', '.join(item.evidence[:3])}")
    elif inp.search_summary:
        lines.append(inp.search_summary)
    elif inp.domain_notes:
        lines.append(inp.domain_notes)
    else:
        lines.append(
            "Xin chào! Mình có thể giúp gì cho bạn về tư vấn sản phẩm?"
            if lang == "vi"
            else "Hello! How can I help you find the right product today?"
        )

    return ResponderOutput(
        message="\n".join(lines),
        mode=mode,
        language=lang,
        referenced_item_ids=[item.item_id for item in inp.recommended_items],
        display_items=list(inp.recommended_items),
        suggested_followups=default_followups(mode, lang),
        grounding_verified=True,
        used_fallback=used_fallback,
        fallback_reason=fallback_reason,
    )


class Guardrails:
    """Pre-LLM mode router & zero-LLM safety gate matching agents/item/guardrails."""

    def __init__(self, *, use_llm_for_simple_modes: bool = False) -> None:
        self.use_llm_for_simple_modes = use_llm_for_simple_modes

    def check(self, inp: ResponderInput) -> GuardrailDecision:
        mode = determine_mode(inp)
        if mode in SIMPLE_ZERO_LLM_MODES and not self.use_llm_for_simple_modes:
            out = build_deterministic_output(inp, mode)
            return GuardrailDecision(
                allowed=False,
                mode=mode,
                reason=f"Zero-LLM deterministic mode: {mode}",
                short_circuit=out,
            )
        return GuardrailDecision(allowed=True, mode=mode)
