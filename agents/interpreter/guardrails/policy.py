"""Guardrails (pre-LLM P1-P6 rules + transient error check) for Interpreter Agent Harness."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from ..schemas import InterpretedRequest, InterpreterInput, LanguageCode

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
_TRAILING_PUNCT_RE = re.compile(r"[!?.…,;:~]+$")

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

EMPTY_INPUT_QUESTION: dict[LanguageCode, str] = {
    "vi": "Bạn vui lòng nhập nhu cầu hoặc loại sản phẩm muốn được tư vấn nhé.",
    "en": "Please tell me what product or recommendation you are looking for.",
}

UNCLEAR_INPUT_QUESTION: dict[LanguageCode, str] = {
    "vi": "Mình chưa hiểu rõ ý bạn. Bạn có thể nhập lại rõ hơn nhu cầu hoặc loại sản phẩm muốn tìm không?",
    "en": "I didn't quite catch that. Could you rephrase what product or help you're looking for?",
}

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
    reason: str = ""
    short_circuit: Optional[InterpretedRequest] = None


def is_transient_error(exc: Exception) -> bool:
    """Return True for overload/timeout/rate-limit errors where raw retry wastes time."""
    status_code = getattr(exc, "status_code", None)
    if status_code in TRANSIENT_STATUS_CODES:
        return True
    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("timeout", "ratelimit", "connection", "internalserver")):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in TRANSIENT_ERROR_MARKERS)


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


def _infer_clarify_language(inp: InterpreterInput) -> LanguageCode:
    raw = inp.user_message.strip()
    if _VIETNAMESE_DIACRITICS_RE.search(raw) or _VIETNAMESE_KEYWORDS_RE.search(raw):
        return "vi"
    for msg in reversed(inp.chat_history):
        if msg.role == "user" and msg.content.strip():
            return detect_language(msg.content)
    return detect_language(raw)


def _clarify_request(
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


def check_pre_llm_rules(inp: InterpreterInput) -> Optional[InterpretedRequest]:
    """Run deterministic P1-P6 fast-path rules BEFORE calling the LLM."""
    raw = inp.user_message.strip()

    # Rule P1: Empty or whitespace-only input
    if not raw:
        lang = _infer_clarify_language(inp)
        return _clarify_request(
            raw_query="",
            language=lang,
            question=EMPTY_INPUT_QUESTION[lang],
            reason="Rule P1: Input rỗng, chuyển sang hỏi lại làm rõ (không gọi LLM).",
        )

    # Rule P2: Punctuation / symbol / emoji-only input
    if not _HAS_ALNUM_RE.search(raw):
        lang = _infer_clarify_language(inp)
        return _clarify_request(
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
            return None
        lang = _infer_clarify_language(inp)
        return _clarify_request(
            raw_query=raw,
            language=lang,
            question=UNCLEAR_INPUT_QUESTION[lang],
            reason="Rule P3: Số thứ tự không khớp sản phẩm nào đã gợi ý trước đó.",
        )

    # Rule P4: Repeated single-character noise (e.g. "aaa", "zzzz")
    compact = re.sub(r"\s+", "", lowered)
    if _REPEATED_SINGLE_CHAR_RE.match(compact):
        lang = _infer_clarify_language(inp)
        return _clarify_request(
            raw_query=raw,
            language=lang,
            question=UNCLEAR_INPUT_QUESTION[lang],
            reason="Rule P4: Input lặp cùng một ký tự vô nghĩa, chuyển sang hỏi lại (không gọi LLM).",
        )

    # Rule P5: Stray 1-character input (e.g. "c", "a", "x")
    if len(compact) == 1 and compact not in ALLOWED_SHORT_REPLIES:
        lang = _infer_clarify_language(inp)
        return _clarify_request(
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


class Guardrails:
    """Policy wrapper matching agents/item/guardrails for pre-LLM checks."""

    def check(self, inp: InterpreterInput) -> GuardrailDecision:
        short = check_pre_llm_rules(inp)
        if short is not None:
            return GuardrailDecision(
                allowed=False,
                reason=short.reasoning_summary,
                short_circuit=short,
            )
        return GuardrailDecision(allowed=True)
