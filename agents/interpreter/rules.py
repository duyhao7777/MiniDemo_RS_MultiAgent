"""Deterministic pre-LLM and post-LLM rules (Harness guardrails) for InterpreterAgent."""

from __future__ import annotations

import logging
import re
from typing import Optional

from .schemas import (
    FeedbackSignal,
    InterpretedRequest,
    InterpreterInput,
    LanguageCode,
    RoutingHint,
)

logger = logging.getLogger(__name__)

# --- Language Detection ---

_VIETNAMESE_DIACRITICS_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩ"
    r"òóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)
_VIETNAMESE_KEYWORDS_RE = re.compile(
    r"\b(toi|minh|ban|giup|tim|goi y|san pham|gia|re hon|dat|khong|thich|mui|so sanh|cai nay|mua|chao|cam on|vang|da|u)\b",
    re.IGNORECASE,
)

# --- Noise / Short Input Detection ---

_HAS_ALNUM_RE = re.compile(r"[^\W_]", re.UNICODE)
_PURE_ITEM_INDEX_RE = re.compile(r"^#?([1-9]\d?)$")
_REPEATED_SINGLE_CHAR_RE = re.compile(r"^(.)\1{2,}$", re.IGNORECASE)

# Valid short replies that should still reach the LLM (never blocked as stray typos).
ALLOWED_SHORT_REPLIES: frozenset[str] = frozenset(
    {
        "ok",
        "oke",
        "okay",
        "co",
        "có",
        "ko",
        "k",
        "khong",
        "không",
        "u",
        "ừ",
        "uh",
        "um",
        "vang",
        "vâng",
        "da",
        "dạ",
        "yes",
        "no",
        "hi",
        "hey",
        "hello",
        "alo",
        "bye",
        "thanks",
        "thank",
        "ty",
        "thx",
        "chao",
        "chào",
    }
)

# Exact normalized chitchat phrases that need zero LLM inference (0.0001s fast-path).
EXACT_CHITCHAT_PHRASES: frozenset[str] = frozenset(
    {
        "chào",
        "chao",
        "chào bạn",
        "chao ban",
        "xin chào",
        "xin chao",
        "chào ad",
        "chào shop",
        "hi",
        "hi bạn",
        "hello",
        "hey",
        "alo",
        "cảm ơn",
        "cam on",
        "cảm ơn bạn",
        "cam on ban",
        "thanks",
        "thank you",
        "tks",
        "tạm biệt",
        "tam biet",
        "bye",
        "goodbye",
    }
)

_TRAILING_PUNCT_RE = re.compile(r"[!?.…,;:~]+$")

# --- Default Routing & Localized Fallback Messages ---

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

EMPTY_INPUT_QUESTION: dict[LanguageCode, str] = {
    "vi": "Bạn vui lòng nhập nhu cầu hoặc loại sản phẩm muốn được tư vấn nhé.",
    "en": "Please tell me what product or recommendation you are looking for.",
}

UNCLEAR_INPUT_QUESTION: dict[LanguageCode, str] = {
    "vi": "Mình chưa hiểu rõ ý bạn. Bạn có thể nhập lại rõ hơn nhu cầu hoặc loại sản phẩm muốn tìm không?",
    "en": "I didn't quite catch that. Could you rephrase what product or help you're looking for?",
}


def detect_language(text: str) -> LanguageCode:
    """Lightweight heuristic language detector ('vi' vs 'en') for fast-paths/fallbacks."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "vi"
    if _VIETNAMESE_DIACRITICS_RE.search(cleaned):
        return "vi"
    if _VIETNAMESE_KEYWORDS_RE.search(cleaned):
        return "vi"
    return "en"


def dedupe_strings(values: list[str]) -> list[str]:
    """Strip empty strings and remove case-insensitive duplicates preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for raw in values:
        item = str(raw).strip()
        if not item:
            continue
        key = item.lower()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _clarify_response(
    *,
    raw_query: str,
    language: LanguageCode,
    question: str,
    reason: str,
) -> InterpretedRequest:
    return InterpretedRequest(
        raw_query=raw_query,
        intent="clarify",
        language=language,
        search_query="",
        rewritten_query=raw_query,
        needs_clarification=True,
        clarifying_questions=[question],
        routing_hints=[],
        confidence=1.0,
        reasoning_summary=reason,
    )


def _infer_clarify_language(inp: InterpreterInput) -> LanguageCode:
    """Use the user's current text if recognizable, otherwise inherit recent history language."""
    raw = inp.user_message.strip()
    if _VIETNAMESE_DIACRITICS_RE.search(raw) or _VIETNAMESE_KEYWORDS_RE.search(raw):
        return "vi"
    for msg in reversed(inp.chat_history):
        if msg.role == "user" and msg.content.strip():
            return detect_language(msg.content)
    return detect_language(raw)


def check_pre_llm_rules(inp: InterpreterInput) -> Optional[InterpretedRequest]:
    """Run deterministic fast-path rules BEFORE calling the LLM.

    Returns an ``InterpretedRequest`` to short-circuit immediately, or ``None``
    when the message should be sent to the LLM for semantic interpretation.
    """
    raw = inp.user_message.strip()

    # Rule P1: Empty or whitespace-only input
    if not raw:
        lang = _infer_clarify_language(inp)
        return _clarify_response(
            raw_query="",
            language=lang,
            question=EMPTY_INPUT_QUESTION[lang],
            reason="Rule P1: Input rỗng, chuyển sang hỏi lại làm rõ (không gọi LLM).",
        )

    # Rule P2: Punctuation/symbol/emoji-only input without letters or digits
    if not _HAS_ALNUM_RE.search(raw):
        lang = _infer_clarify_language(inp)
        return _clarify_response(
            raw_query=raw,
            language=lang,
            question=UNCLEAR_INPUT_QUESTION[lang],
            reason="Rule P2: Input chỉ gồm dấu câu/ký tự đặc biệt, chuyển sang hỏi lại (không gọi LLM).",
        )

    lowered = raw.lower()

    # Rule P3: Pure item-index selection (e.g. "1", "2", "#2")
    index_match = _PURE_ITEM_INDEX_RE.match(lowered)
    if index_match:
        idx = int(index_match.group(1))
        if inp.last_recommended_items and 1 <= idx <= len(inp.last_recommended_items):
            return None  # Valid reference -> let LLM resolve against last_recommended_items
        lang = _infer_clarify_language(inp)
        return _clarify_response(
            raw_query=raw,
            language=lang,
            question=UNCLEAR_INPUT_QUESTION[lang],
            reason="Rule P3: Số thứ tự không khớp sản phẩm nào đã gợi ý trước đó.",
        )

    # Rule P4: Repeated single-character noise (e.g. "aaa", "zzzz", "cccc")
    compact = re.sub(r"\s+", "", lowered)
    if _REPEATED_SINGLE_CHAR_RE.match(compact):
        lang = _infer_clarify_language(inp)
        return _clarify_response(
            raw_query=raw,
            language=lang,
            question=UNCLEAR_INPUT_QUESTION[lang],
            reason="Rule P4: Input lặp cùng một ký tự vô nghĩa, chuyển sang hỏi lại (không gọi LLM).",
        )

    # Rule P5: Stray 1-character input (e.g. "c", "a", "x") not in ALLOWED_SHORT_REPLIES
    if len(compact) == 1 and compact not in ALLOWED_SHORT_REPLIES:
        lang = _infer_clarify_language(inp)
        return _clarify_response(
            raw_query=raw,
            language=lang,
            question=UNCLEAR_INPUT_QUESTION[lang],
            reason="Rule P5: Input chỉ có 1 ký tự lẻ không rõ nghĩa, chuyển sang hỏi lại (không gọi LLM).",
        )

    # Rule P6: Exact unambiguous greetings/thanks/goodbyes -> zero-LLM chitchat
    normalized_phrase = _TRAILING_PUNCT_RE.sub("", " ".join(lowered.split())).strip()
    if normalized_phrase in EXACT_CHITCHAT_PHRASES:
        lang = detect_language(raw)
        return InterpretedRequest(
            raw_query=raw,
            intent="chitchat",
            language=lang,
            search_query="",
            rewritten_query=raw,
            routing_hints=[],
            confidence=1.0,
            reasoning_summary="Rule P6: Câu chào hỏi/cảm ơn/tạm biệt ngắn, xử lý nhanh không cần gọi LLM.",
        )

    return None


def apply_post_llm_rules(
    result: InterpretedRequest,
    inp: InterpreterInput,
) -> InterpretedRequest:
    """Apply deterministic guardrails and normalization AFTER LLM parsing."""
    domain = inp.domain_context
    raw_query = inp.user_message.strip()

    # Rule G1: Always preserve unmodified raw_query
    result.raw_query = raw_query

    # Rule G2: Ensure rewritten_query / search_query consistency by intent
    if not result.rewritten_query.strip():
        result.rewritten_query = raw_query

    if result.intent in ("recommend", "compare", "ask_detail"):
        if not result.search_query.strip():
            result.search_query = raw_query
    elif result.intent in ("chitchat", "out_of_scope", "clarify"):
        result.search_query = ""

    # Rule G3: Clamp confidence to [0.0, 1.0]
    result.confidence = max(0.0, min(1.0, float(result.confidence)))

    # Rule G4: Sanitize filters (top_k, rating, price bounds, currency, dedupe)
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

    # Rule G5: Guarantee feedback_signal exists for feedback intent
    if result.intent == "feedback" and result.feedback_signal is None:
        result.feedback_signal = FeedbackSignal(
            sentiment="neutral",
            target_item_ids=list(result.references.resolved_item_ids),
            target_item_names=list(result.references.resolved_item_names),
            reason=raw_query,
            action_hint="update_profile",
        )

    # Rule G6: Sync clarification flag and questions (max 3)
    result.clarifying_questions = dedupe_strings(result.clarifying_questions)[:3]
    if result.intent == "clarify":
        result.needs_clarification = True
    if result.needs_clarification and not result.clarifying_questions:
        result.clarifying_questions = [DEFAULT_CLARIFY_QUESTION[result.language]]

    # Rule G7: Deduplicate reference resolution lists
    result.references.resolved_item_ids = dedupe_strings(
        result.references.resolved_item_ids
    )
    result.references.resolved_item_names = dedupe_strings(
        result.references.resolved_item_names
    )

    # Rule G8: Fill default routing_hints if missing, deduplicate otherwise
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
