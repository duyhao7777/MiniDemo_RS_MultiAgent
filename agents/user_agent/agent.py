"""Hybrid User Agent built with LangGraph (LLM Decision Core + Content-Based Profiling Tools).

Design principles:
- Domain-agnostic: works identically across e-commerce, movies, music, travel, etc.
- Configurable OpenAI-compatible LLM (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL`,
  `LLM_MODEL`, and `LLM_FALLBACK_MODELS`).
- Resilient execution:
    * Automatic retry (up to 2 retries with 2s -> 4s exponential backoff) on transient
      HTTP errors (429, 500, 502, 503, 504) or connection/timeout errors.
    * Automatic model failover across `LLM_FALLBACK_MODELS`.
    * Safe automatic fallback to `OfflineDemoLLM` if all live models fail, recording
      exact reasons in `reasoning_trace` without crashing.
- Hybrid architecture:
    * LLM decides which memory/profiling tools to invoke and extracts nuanced
      `short_term_preferences`, `hard_constraints`, and `profile_summary` from `query`.
    * Deterministic Content-Based TF-IDF + Time-Decay supplies exact `user_vector`,
      `is_cold_start`, and `episodic_notes` without LLM hallucination.
- Clean integration entry points for Manager Agent & Feedback Agent:
    * `run_user_agent(request: UserAgentRequest) -> UserAgentResponse`
    * `update_user_feedback(event: FeedbackEvent) -> dict`
"""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
from typing import Annotated, Any, Callable, Optional, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import ValidationError

from agents.user_agent.content_based import COLD_START_MIN_INTERACTIONS, build_user_content_profile
from agents.user_agent.knowledge_base import UserKnowledgeBase, get_default_kb
from agents.user_agent.schemas import (
    FeedbackEvent,
    LLMSynthesisOutput,
    UserAgentRequest,
    UserAgentResponse,
)
from agents.user_agent.tools import create_user_agent_tools

load_dotenv()

DEFAULT_LLM_MODEL = "gemini-flash-lite-latest"
DEFAULT_LLM_FALLBACK_MODELS = "gemini-flash-lite-latest,gemma-4-31b-it,gemini-2.5-flash"
TRANSIENT_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_RETRY_DELAYS: tuple[float, ...] = (2.0, 4.0)

SYSTEM_PROMPT = """You are a domain-agnostic User Agent inside a Multi-Agent Recommender System.
Your job is to build an accurate, structured representation of a user for the downstream Manager Agent, regardless of domain (e-commerce, movies, music, books, travel, etc.) and language (English, Vietnamese with diacritics, or Vietnamese without diacritics).

You have 4 tools available:
1. `handle_cold_start_check(user_id)` - Check interaction count and whether the user is cold-start (< 3 interactions).
2. `get_user_profile(user_id)` - Fetch demographics, stated preferences, and stored hard constraints from SQLite.
3. `analyze_user_behavior_and_vector(user_id)` - Run Content-Based Weighted TF-IDF + Time-Decay over interaction history.
4. `retrieve_episodic_memory(user_id, query)` - Retrieve semantically relevant episodic feedback notes from ChromaDB.

Decision policy:
- Always start by calling `handle_cold_start_check(user_id)`.
- If `use_history` is true:
  * Call `get_user_profile(user_id)`.
  * If the user has interactions (especially warm users with >= 3 interactions), call `analyze_user_behavior_and_vector(user_id)` and `retrieve_episodic_memory(user_id, query)`.
  * If the user is cold-start (0 interactions), do NOT invent long-term history; focus on extracting `short_term_preferences` and `hard_constraints` from the current `query` (and any stated profile fields if relevant).
- If `use_history` is false:
  * Treat this as a session-only request: focus strictly on `query` to extract `short_term_preferences`, `negative_preferences`, and `hard_constraints`, without using stored historical constraints or interaction vectors.

Definitions (strictly distinguish these 5 categories):
- `hard_constraints`: Mandatory Pass/Fail filtering conditions applicable to the CURRENT query (e.g., strict price ceiling, strict runtime limit, mandatory exclusion like allergies or "không lấy hàng cũ" / "no horror"). NEVER put soft/flexible desires or hedged phrases ("where possible", "ideally", "prefer", "avoid clutter", "ưu tiên", "nếu có thể", "hạn chế") into `hard_constraints`.
- `short_term_preferences`: Immediate, flexible needs and soft preferences extracted from the current session query (e.g., "pin trâu", "portable", "cafe-friendly").
- `long_term_preferences`: Stable long-term preferences backed by historical profile/interactions. Do NOT overwrite or erase long-term preferences just because of a single session query.
- `negative_preferences`: Disliked traits or soft avoidance preferences (e.g., "avoid clutter", "bulky", "hạn chế máy nặng", "cheap-plastic").
- Context-aware historical constraint filtering rules:
  1. Query overrides Profile on conflict: If the current query specifies a constraint (e.g., budget/price or runtime) that conflicts with a stored historical constraint (e.g., query says "dưới 2 triệu" while profile says "budget <= $250"), keep ONLY the current query constraint in `hard_constraints` and put the overridden one in `dropped_stored_constraints`.
  2. Context/Category Relevance: Retain a stored historical constraint ONLY if it still applies to the current query's item category/context AND does not conflict with the query (e.g., "no wired peripherals" applies to keyboards/mice/headsets, NOT to buying a smartphone). Do NOT drop relevant, non-conflicting stored constraints mechanically.
  3. Preserve exact operator, numeric value, and currency — NEVER convert currencies:
     - Strict less-than ("dưới", "duoi", "under", "below", "<") -> `<` (e.g., "dưới 2 triệu" / "duoi 2 trieu" -> "price < 2000000 VND"; "under $180" -> "price < 180 USD").
     - Less-than-or-equal ("không quá", "khong qua", "tối đa", "toi da", "trở xuống", "up to", "at most", "<=") -> `<=` (e.g., "không quá 2 triệu" -> "price <= 2000000 VND").
  4. Never invent constraints or preferences unsupported by the query or tool outputs.

Once you have gathered all required evidence, STOP calling tools and reply with ONLY a valid JSON object (no markdown commentary outside the JSON) containing these exact keys:
{
  "profile_summary": "Concise 1-3 sentence synthesis of the user's profile and current intent.",
  "long_term_preferences": ["list of stable positive preferences from history/profile; empty list if cold-start or use_history=false"],
  "short_term_preferences": ["list of immediate flexible needs/soft preferences extracted from the current query"],
  "negative_preferences": ["list of attributes, tags, or soft avoidances the user dislikes or wants to minimize"],
  "hard_constraints": ["list of STRICT mandatory constraints applicable ONLY to the current query (current query constraints + relevant non-conflicting stored constraints)"],
  "retained_stored_constraints": ["subset of stored profile constraints kept because they are relevant and non-conflicting"],
  "dropped_stored_constraints": ["subset of stored profile constraints dropped due to conflict or category irrelevance"],
  "top_keywords": ["ordered list of the most important retrieval keywords combining current query and relevant profile terms"],
  "reasoning_summary": "Brief explanation of how you filtered historical constraints, separated hard vs soft preferences, and synthesized intent."
}
"""


class UserAgentState(TypedDict):
    """LangGraph state for the Hybrid User Agent loop."""

    messages: Annotated[list[BaseMessage], add_messages]
    request: UserAgentRequest
    tool_outputs: dict[str, Any]
    reasoning_trace: list[str]
    step_count: int
    final_response: Optional[UserAgentResponse]


def _strip_vietnamese_diacritics(text: str) -> str:
    """Normalize Vietnamese (with/without diacritics) and English text for comparison."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.lower()


def _format_numeric_value(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def _parse_number(raw: str) -> float:
    return float(raw.replace(",", ".").strip())


def _is_budget_constraint(text: str) -> bool:
    norm = _strip_vietnamese_diacritics(text)
    return bool(
        re.search(
            r"(?:\bbudget\b|\bprice\b|\bgia\b|\bngan sach\b|\$|\busd\b|\bvnd\b|\beur\b|"
            r"\b\d+(?:[.,]\d+)?\s*(?:trieu|tr|k|nghin|ngan|dong|d)\b)",
            norm,
        )
    )


def _is_runtime_constraint(text: str) -> bool:
    norm = _strip_vietnamese_diacritics(text)
    return bool(
        re.search(
            r"(?:\bruntime\b|\bduration\b|\bthoi luong\b|"
            r"\b\d+(?:[.,]\d+)?\s*(?:minutes?|mins?|hours?|hrs?|phut|gio)\b)",
            norm,
        )
    )


def _is_weight_constraint(text: str) -> bool:
    norm = _strip_vietnamese_diacritics(text)
    return bool(
        re.search(
            r"(?:\bweight\b|\btrong luong\b|\bcan nang\b|\b\d+(?:[.,]\d+)?\s*(?:kg|grams?|g)\b)",
            norm,
        )
    )


_SOFT_HEDGING_PATTERNS = (
    r"\bwhere possible\b",
    r"\bif possible\b",
    r"\bideally\b",
    r"\bpreferably\b",
    r"\bprefer\b",
    r"\bpreferred\b",
    r"\bnice to have\b",
    r"\bwould like\b",
    r"\bif available\b",
    r"\boptional\b",
    r"\btry to\b",
    r"\bneu co the\b",
    r"\buu tien\b",
    r"\bmong muon\b",
    r"\btot nhat la\b",
    r"\bnen co\b",
    r"\bcang tot\b",
    r"\bthich hon\b",
    r"\bneu duoc\b",
    r"\bco the thi\b",
)

_SOFT_NEGATIVE_PATTERNS = (
    r"\bavoid\b",
    r"\bminimize\b",
    r"\bless\s+\w+",
    r"\bhan che\b",
    r"\bbot\s+\w+",
    r"\bnothing too\b",
)


def _classify_constraint_hardness(text: str) -> str:
    """Classify a candidate constraint as 'hard', 'soft_positive', or 'soft_negative'.

    Acts as a bilingual (Vietnamese + English) business guard to prevent flexible
    preferences or soft avoidances from polluting `hard_constraints`.
    """
    norm = _strip_vietnamese_diacritics(text).strip()
    if not norm:
        return "soft_positive"

    has_soft_hedge = any(re.search(pat, norm) for pat in _SOFT_HEDGING_PATTERNS)
    has_neg_intent = bool(
        re.search(r"\b(?:no|not|without|avoid|never|khong|tranh|han che|nothing)\b", norm)
    )
    if has_soft_hedge:
        return "soft_negative" if has_neg_intent else "soft_positive"

    if any(re.search(pat, norm) for pat in _SOFT_NEGATIVE_PATTERNS):
        return "soft_negative"

    return "hard"


def _extract_query_signals(query: str) -> tuple[list[str], list[str], list[str]]:
    """Extract evidence-backed (hard_constraints, soft_positive, soft_negative) from query.

    Preserves exact operators (`<` vs `<=` vs `>` vs `>=`), numeric values, and currencies
    without converting between currencies, across Vietnamese (with/without diacritics) and English.
    """
    hard: list[str] = []
    soft_pos: list[str] = []
    soft_neg: list[str] = []

    norm_full = _strip_vietnamese_diacritics(query)

    # 1. Vietnamese VND price constraints (exact operator & value, no currency conversion)
    vnd_multipliers = {
        "trieu": 1_000_000,
        "tr": 1_000_000,
        "k": 1_000,
        "nghin": 1_000,
        "ngan": 1_000,
        "vnd": 1,
        "dong": 1,
        "d": 1,
    }
    vnd_patterns = [
        (
            "<=",
            r"(?:khong qua|toi da|<=|gia toi da|muc gia toi da)\s*(\d+(?:[.,]\d+)?)\s*(trieu|tr|k|nghin|ngan|vnd|dong|d)\b",
        ),
        (
            "<=",
            r"(\d+(?:[.,]\d+)?)\s*(trieu|tr|k|nghin|ngan|vnd|dong|d)\s*(?:tro xuong|do lai)\b",
        ),
        (
            "<",
            r"(?:duoi|nho hon|it hon|(?<!<)<(?!=))\s*(\d+(?:[.,]\d+)?)\s*(trieu|tr|k|nghin|ngan|vnd|dong|d)\b",
        ),
        (
            ">=",
            r"(?:toi thieu|>=|tu)\s*(\d+(?:[.,]\d+)?)\s*(trieu|tr|k|nghin|ngan|vnd|dong|d)\s*(?:tro len)?\b",
        ),
        (
            ">",
            r"(?:tren|lon hon|(?<!>)>(?!=))\s*(\d+(?:[.,]\d+)?)\s*(trieu|tr|k|nghin|ngan|vnd|dong|d)\b",
        ),
    ]
    for op, pat in vnd_patterns:
        for m in re.finditer(pat, norm_full):
            amount = _parse_number(m.group(1)) * vnd_multipliers[m.group(2)]
            hard.append(f"price {op} {_format_numeric_value(amount)} VND")

    # 2. English USD price constraints (exact operator & value, no currency conversion)
    usd_patterns = [
        (
            "<=",
            r"(?:<=|at most|up to|max(?:imum)?(?:\s+budget)?|budget\s*<=)\s*(?:\$\s*(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*(?:usd|dollars?)\b)",
        ),
        (
            "<",
            r"(?:under|below|less than|(?<!<)<(?!=))\s*(?:\$\s*(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*(?:usd|dollars?)\b)",
        ),
        (
            ">=",
            r"(?:>=|at least|min(?:imum)?)\s*(?:\$\s*(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*(?:usd|dollars?)\b)",
        ),
        (
            ">",
            r"(?:over|above|more than|(?<!>)>(?!=))\s*(?:\$\s*(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*(?:usd|dollars?)\b)",
        ),
    ]
    for op, pat in usd_patterns:
        for m in re.finditer(pat, norm_full):
            raw_num = m.group(1) or m.group(2)
            if raw_num:
                amount = _parse_number(raw_num)
                hard.append(f"price {op} {_format_numeric_value(amount)} USD")

    # 3. Runtime / duration constraints (Vietnamese + English)
    unit_map = {
        "minute": "minutes",
        "minutes": "minutes",
        "min": "minutes",
        "mins": "minutes",
        "phut": "minutes",
        "hour": "hours",
        "hours": "hours",
        "hr": "hours",
        "hrs": "hours",
        "gio": "hours",
    }
    runtime_patterns = [
        (
            "<=",
            r"(?:<=|at most|up to|khong qua|toi da)\s*(\d+(?:[.,]\d+)?)\s*(minutes?|mins?|hours?|hrs?|phut|gio)\b",
        ),
        (
            "<",
            r"(?:under|below|less than|duoi|(?<!<)<(?!=))\s*(\d+(?:[.,]\d+)?)\s*(minutes?|mins?|hours?|hrs?|phut|gio)\b",
        ),
    ]
    for op, pat in runtime_patterns:
        for m in re.finditer(pat, norm_full):
            val = _parse_number(m.group(1))
            unit = unit_map[m.group(2)]
            hard.append(f"runtime {op} {_format_numeric_value(val)} {unit}")

    # 4. Weight constraints (Vietnamese + English)
    weight_patterns = [
        ("<=", r"(?:<=|at most|up to|khong qua|toi da)\s*(\d+(?:[.,]\d+)?)\s*(kg|grams?|g)\b"),
        ("<", r"(?:under|below|duoi|(?<!<)<(?!=))\s*(\d+(?:[.,]\d+)?)\s*(kg|grams?|g)\b"),
    ]
    for op, pat in weight_patterns:
        for m in re.finditer(pat, norm_full):
            val = _parse_number(m.group(1))
            unit = "g" if m.group(2).startswith("g") else "kg"
            hard.append(f"weight {op} {_format_numeric_value(val)}{unit}")

    # 5. Clause-level soft preferences vs hard exclusions (preserving original text/diacritics)
    clauses = [c.strip() for c in re.split(r"[,;.\n]+", query) if c.strip()]
    for clause in clauses:
        ncl = _strip_vietnamese_diacritics(clause)
        hardness = _classify_constraint_hardness(clause)

        if hardness == "soft_positive":
            soft_pos.append(clause)
            continue
        if hardness == "soft_negative":
            soft_neg.append(clause)
            continue

        # Strict Vietnamese exclusion clauses (only when not soft-hedged)
        if re.search(
            r"\b(?:khong lay|khong dung|khong mua|khong chon|tuyet doi khong|khong nhan)\b",
            ncl,
        ):
            hard.append(clause)
            continue

        # Strict English exclusion phrases (only when not soft-hedged)
        for m in re.finditer(r"\bno\s+[a-zA-Z0-9\s-]{2,30}", clause, flags=re.IGNORECASE):
            phrase = m.group(0).strip().rstrip(".,;!")
            if _classify_constraint_hardness(phrase) == "hard":
                hard.append(phrase)

    return _dedupe_strings(hard), _dedupe_strings(soft_pos), _dedupe_strings(soft_neg)


def _tokenize_content_words(text: str) -> set[str]:
    norm = _strip_vietnamese_diacritics(text)
    stopwords = {
        "the", "and", "for", "with", "that", "this", "from", "need", "want", "looking",
        "recommend", "suggest", "ideally", "under", "below", "about", "something", "into",
        "budget", "price", "no", "not", "only", "tim", "cho", "toi", "mot", "duoi",
        "khong", "qua", "trieu", "vnd", "usd", "can", "mua", "xem", "co", "cua",
    }
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", norm)
        if len(tok) > 2 and tok not in stopwords and not tok.isdigit()
    }


def _filter_stored_constraints_for_context(
    stored_constraints: Sequence[str],
    query: str,
    query_hard_constraints: Sequence[str],
    behavior_tags: Sequence[str],
    recent_items: Sequence[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Conservatively filter historical stored constraints for safe fallback mode.

    Rules:
    - Drop any stored constraint whose dimension (budget, runtime, weight) conflicts
      with an explicit constraint in the current query.
    - Only retain non-conflicting stored constraints when there is lexical/context
      evidence that the current query overlaps with the constraint or user's history.
    - When in doubt (cross-category query with no overlap), withhold stored constraints
      rather than injecting irrelevant historical filters.
    """
    has_query_budget = any(_is_budget_constraint(c) for c in query_hard_constraints)
    has_query_runtime = any(_is_runtime_constraint(c) for c in query_hard_constraints)
    has_query_weight = any(_is_weight_constraint(c) for c in query_hard_constraints)

    query_tokens = _tokenize_content_words(query)
    history_tokens: set[str] = set()
    for tag in behavior_tags:
        history_tokens |= _tokenize_content_words(str(tag))
    for item in recent_items:
        history_tokens |= _tokenize_content_words(str(item.get("item_name", "")))
        for tag in item.get("item_tags", []):
            history_tokens |= _tokenize_content_words(str(tag))

    # Minimal bilingual equivalence cues for common movie/peripheral/home domains
    norm_query = _strip_vietnamese_diacritics(query)
    domain_equivalents = {
        "movie": ({"movie", "film", "cinema", "watch", "documentary", "series"}, ("xem phim", "phim ")),
        "peripheral": (
            {"keyboard", "mouse", "headset", "headphone", "headphones", "peripheral", "peripherals", "chuot"},
            ("ban phim", "tai nghe"),
        ),
        "home": ({"kitchen", "kitchenware", "home", "bedding", "ceramic", "bamboo"}, ("nha bep", "do gia dung")),
    }
    history_in_query_domain = bool(query_tokens & history_tokens)
    if not history_in_query_domain:
        for vocab, phrases in domain_equivalents.values():
            query_matches = bool(query_tokens & vocab) or any(p in norm_query for p in phrases)
            history_matches = bool(history_tokens & vocab)
            if query_matches and history_matches:
                history_in_query_domain = True
                break

    retained: list[str] = []
    dropped: list[str] = []

    for constraint in stored_constraints:
        if has_query_budget and _is_budget_constraint(constraint):
            dropped.append(f"{constraint} (overridden by current query budget)")
            continue
        if has_query_runtime and _is_runtime_constraint(constraint):
            dropped.append(f"{constraint} (overridden by current query runtime)")
            continue
        if has_query_weight and _is_weight_constraint(constraint):
            dropped.append(f"{constraint} (overridden by current query weight)")
            continue

        c_tokens = _tokenize_content_words(constraint)
        if (query_tokens & c_tokens) or history_in_query_domain:
            retained.append(constraint)
        else:
            dropped.append(f"{constraint} (not relevant to current query context)")

    return _dedupe_strings(retained), dropped


def _post_validate_constraints(
    llm_output: LLMSynthesisOutput,
    stored_constraints: Sequence[str],
    query: str,
    use_history: bool,
    trace: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Apply Phase 1 business guards on validated LLM synthesis output.

    - Separates any soft-hedged items out of `hard_constraints` into soft/negative preferences.
    - Ensures explicit current query budget/runtime/weight constraints override conflicting
      stored historical constraints without converting currencies.
    - Never blindly appends all `stored_constraints`.
    """
    query_hard, _, _ = _extract_query_signals(query)
    has_query_budget = any(_is_budget_constraint(c) for c in query_hard)
    has_query_runtime = any(_is_runtime_constraint(c) for c in query_hard)
    has_query_weight = any(_is_weight_constraint(c) for c in query_hard)

    stored_lower = {c.strip().lower() for c in stored_constraints if c.strip()}
    candidates = list(llm_output.hard_constraints)
    if use_history:
        for rc in llm_output.retained_stored_constraints:
            if rc.strip().lower() in stored_lower:
                candidates.append(rc)

    clean_hard: list[str] = []
    demoted_soft_pos: list[str] = []
    demoted_soft_neg: list[str] = []

    for item in _dedupe_strings(candidates):
        item_lower = item.lower()

        # Respect use_history=False strictly
        if not use_history and item_lower in stored_lower:
            trace.append(
                f"[Constraint Guard] Removed historical constraint '{item}' because use_history=False."
            )
            continue

        # Demote soft/hedged phrases out of hard_constraints (Vietnamese & English)
        hardness = _classify_constraint_hardness(item)
        if hardness == "soft_positive":
            demoted_soft_pos.append(item)
            trace.append(
                f"[Hard/Soft Guard] Demoted soft preference '{item}' from hard_constraints to short_term_preferences."
            )
            continue
        if hardness == "soft_negative":
            demoted_soft_neg.append(item)
            trace.append(
                f"[Hard/Soft Guard] Demoted soft avoidance '{item}' from hard_constraints to negative_preferences."
            )
            continue

        # Drop stored constraints that conflict with explicit current query constraints
        if item_lower in stored_lower:
            if has_query_budget and _is_budget_constraint(item):
                trace.append(
                    f"[Constraint Conflict Guard] Dropped historical budget constraint '{item}' (overridden by query)."
                )
                continue
            if has_query_runtime and _is_runtime_constraint(item):
                trace.append(
                    f"[Constraint Conflict Guard] Dropped historical runtime constraint '{item}' (overridden by query)."
                )
                continue
            if has_query_weight and _is_weight_constraint(item):
                trace.append(
                    f"[Constraint Conflict Guard] Dropped historical weight constraint '{item}' (overridden by query)."
                )
                continue

        clean_hard.append(item)

    if llm_output.dropped_stored_constraints:
        trace.append(
            f"[Context Filter] LLM dropped historical constraints: {llm_output.dropped_stored_constraints}."
        )

    return _dedupe_strings(clean_hard), _dedupe_strings(demoted_soft_pos), _dedupe_strings(demoted_soft_neg)


def _build_safe_fallback_synthesis(
    req: UserAgentRequest,
    *,
    is_cold_start: bool,
    behavior_data: dict[str, Any],
    stored_constraints: Sequence[str],
    stated_liked: Sequence[str],
    stated_disliked: Sequence[str],
    trace: list[str],
) -> LLMSynthesisOutput:
    """Build a strictly evidence-based fallback synthesis when LLM output is missing or invalid.

    Never copies raw error messages into preferences and never blindly merges all stored constraints.
    """
    query_hard, query_soft_pos, query_soft_neg = _extract_query_signals(req.query)
    top_pos_tags = _as_string_list(behavior_data.get("top_positive_tags")) if req.use_history else []
    top_neg_tags = _as_string_list(behavior_data.get("top_negative_tags")) if req.use_history else []
    recent_items = behavior_data.get("recent_interactions") or []

    retained_stored: list[str] = []
    dropped_stored: list[str] = []
    if req.use_history and stored_constraints:
        retained_stored, dropped_stored = _filter_stored_constraints_for_context(
            stored_constraints=stored_constraints,
            query=req.query,
            query_hard_constraints=query_hard,
            behavior_tags=[*top_pos_tags, *stated_liked],
            recent_items=recent_items,
        )
        if dropped_stored:
            trace.append(
                f"[Fallback Context Filter] Withheld historical constraints: {dropped_stored}."
            )

    query_tokens = list(_tokenize_content_words(req.query))[:6]
    short_term = _dedupe_strings([*query_soft_pos, *query_tokens])
    long_term = _dedupe_strings([*top_pos_tags, *stated_liked]) if req.use_history else []
    negative = _dedupe_strings(
        [*query_soft_neg, *(top_neg_tags + list(stated_disliked) if req.use_history else [])]
    )
    hard_constraints = _dedupe_strings([*query_hard, *retained_stored])
    top_keywords = _dedupe_strings([*query_tokens, *(top_pos_tags[:4] if req.use_history else [])])[:10]

    mode_label = "Cold-start" if is_cold_start else "Warm"
    summary = (
        f"[Deterministic Fallback] {mode_label} user '{req.user_id}' "
        f"with current query: '{req.query}'."
    )

    return LLMSynthesisOutput(
        profile_summary=summary,
        long_term_preferences=long_term,
        short_term_preferences=short_term,
        negative_preferences=negative,
        hard_constraints=hard_constraints,
        retained_stored_constraints=retained_stored,
        dropped_stored_constraints=dropped_stored,
        top_keywords=top_keywords,
        reasoning_summary="Built safe evidence-based fallback synthesis with context-aware constraint filtering.",
    )


class OfflineDemoLLM:
    """Safe offline heuristic Decision Core used when no API key is set or all live models fail."""

    def bind_tools(self, tools: list[Any]) -> "OfflineDemoLLM":
        return self

    @staticmethod
    def _extract_fields(messages: Sequence[BaseMessage]) -> tuple[str, str, bool]:
        user_id, query, use_history = "", "", True
        for msg in messages:
            if isinstance(msg, HumanMessage):
                txt = str(msg.content)
                m_uid = re.search(r"- user_id:\s*(.+)", txt)
                m_q = re.search(r"- query:\s*(.+)", txt)
                m_h = re.search(r"- use_history:\s*(True|False)", txt)
                if m_uid:
                    user_id = m_uid.group(1).strip()
                if m_q:
                    query = m_q.group(1).strip()
                if m_h:
                    use_history = m_h.group(1) == "True"
        return user_id, query, use_history

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        user_id, query, use_history = self._extract_fields(messages)
        tool_results: dict[str, dict[str, Any]] = {}
        for msg in messages:
            if isinstance(msg, ToolMessage) and msg.name:
                try:
                    tool_results[msg.name] = json.loads(str(msg.content))
                except json.JSONDecodeError:
                    tool_results[msg.name] = {}

        if "handle_cold_start_check" not in tool_results:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "offline_c1",
                        "name": "handle_cold_start_check",
                        "args": {"user_id": user_id},
                    }
                ],
            )

        is_cold = bool(tool_results["handle_cold_start_check"].get("is_cold_start", True))
        inter_count = int(tool_results["handle_cold_start_check"].get("interaction_count", 0))

        if use_history and "get_user_profile" not in tool_results:
            calls = [
                {
                    "id": "offline_c2",
                    "name": "get_user_profile",
                    "args": {"user_id": user_id},
                }
            ]
            if inter_count > 0:
                calls.append(
                    {
                        "id": "offline_c3",
                        "name": "analyze_user_behavior_and_vector",
                        "args": {"user_id": user_id},
                    }
                )
                calls.append(
                    {
                        "id": "offline_c4",
                        "name": "retrieve_episodic_memory",
                        "args": {"user_id": user_id, "query": query},
                    }
                )
            return AIMessage(content="", tool_calls=calls)

        behavior = tool_results.get("analyze_user_behavior_and_vector", {})
        profile = tool_results.get("get_user_profile", {})
        pos_tags = behavior.get("top_positive_tags", [])
        neg_tags = behavior.get("top_negative_tags", [])
        stored_constraints = _as_string_list(profile.get("constraints")) if use_history else []
        recent_items = behavior.get("recent_interactions") or []

        query_hard, query_soft_pos, query_soft_neg = _extract_query_signals(query)
        retained_stored: list[str] = []
        dropped_stored: list[str] = []
        if use_history and stored_constraints:
            retained_stored, dropped_stored = _filter_stored_constraints_for_context(
                stored_constraints=stored_constraints,
                query=query,
                query_hard_constraints=query_hard,
                behavior_tags=pos_tags,
                recent_items=recent_items,
            )

        query_tokens = list(_tokenize_content_words(query))[:6]
        short_terms = _dedupe_strings([*query_soft_pos, *query_tokens])

        summary = (
            f"[Offline Demo Synthesis] {'Cold-start' if is_cold else 'Warm'} user '{user_id}' "
            f"({inter_count} interactions). Current intent: '{query}'."
        )
        payload = {
            "profile_summary": summary,
            "long_term_preferences": pos_tags[:6] if use_history else [],
            "short_term_preferences": short_terms,
            "negative_preferences": _dedupe_strings([*query_soft_neg, *(pos_tags[:0] if not use_history else neg_tags[:6])]),
            "hard_constraints": _dedupe_strings([*query_hard, *retained_stored]),
            "retained_stored_constraints": retained_stored,
            "dropped_stored_constraints": dropped_stored,
            "top_keywords": _dedupe_strings([*query_tokens, *(pos_tags[:4] if use_history else [])])[:10],
            "reasoning_summary": (
                f"Combined cold-start check ({is_cold}), TF-IDF time-decay profile, "
                f"context-aware constraint filtering, and query intent extraction."
            ),
        }
        return AIMessage(content=json.dumps(payload, ensure_ascii=False))


def resolve_candidate_models(
    primary_model: Optional[str] = None,
    fallback_models: Optional[Sequence[str] | str] = None,
) -> list[str]:
    """Build an ordered, deduplicated list of LLM model names from env or arguments."""
    load_dotenv()
    resolved_primary = (
        primary_model
        if primary_model is not None
        else os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL)
    ).strip() or DEFAULT_LLM_MODEL

    if fallback_models is None:
        raw_fallbacks = os.getenv("LLM_FALLBACK_MODELS", DEFAULT_LLM_FALLBACK_MODELS)
        fallback_list = [m.strip() for m in raw_fallbacks.split(",") if m.strip()]
    elif isinstance(fallback_models, str):
        fallback_list = [m.strip() for m in fallback_models.split(",") if m.strip()]
    else:
        fallback_list = [str(m).strip() for m in fallback_models if str(m).strip()]

    candidates: list[str] = []
    seen: set[str] = set()
    for name in [resolved_primary, *fallback_list]:
        key = name.lower()
        if key not in seen:
            seen.add(key)
            candidates.append(name)
    return candidates


def _extract_http_status(exc: BaseException) -> Optional[int]:
    """Extract an HTTP status code from OpenAI/httpx/wrapped exceptions if present."""
    current: Optional[BaseException] = exc
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        status = getattr(current, "status_code", None)
        if isinstance(status, int):
            return status
        response = getattr(current, "response", None)
        if response is not None:
            resp_status = getattr(response, "status_code", None)
            if isinstance(resp_status, int):
                return resp_status
        current = current.__cause__ or current.__context__

    match = re.search(r"(?:Error code:|HTTP(?:/\d(?:\.\d)?)?\s+)\s*(\d{3})\b", str(exc))
    if match:
        return int(match.group(1))
    return None


def _is_transient_llm_error(exc: BaseException) -> bool:
    """Return True for transient server/rate-limit/network errors that should be retried."""
    status = _extract_http_status(exc)
    if status is not None:
        return status in TRANSIENT_HTTP_STATUS_CODES

    transient_class_names = {
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "InternalServerError",
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "RemoteProtocolError",
    }
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if type(exc).__name__ in transient_class_names:
        return True
    return False


def _format_error_reason(exc: BaseException) -> str:
    status = _extract_http_status(exc)
    err_type = type(exc).__name__
    msg = str(exc).strip().replace("\n", " ")
    if len(msg) > 160:
        msg = msg[:157] + "..."
    if status is not None:
        return f"HTTP {status} {err_type}: {msg}"
    return f"{err_type}: {msg}"


class _GeminiCompatibleChatOpenAI(ChatOpenAI):
    """ChatOpenAI subclass that preserves Gemini `thought_signature` on tool calls.

    Gemini's OpenAI-compatible endpoint requires `extra_content.google.thought_signature`
    to be echoed back on assistant `tool_calls` in multi-turn tool-calling loops.
    Standard `langchain_openai.ChatOpenAI` strips `extra_content`, triggering HTTP 400.
    For non-Gemini endpoints (OpenAI, Groq, etc.), payload serialization is untouched.
    """

    def _is_gemini_endpoint(self) -> bool:
        base = str(getattr(self, "openai_api_base", "") or "")
        return "generativelanguage.googleapis.com" in base.lower()

    def _create_chat_result(
        self,
        response: Any,
        generation_info: Optional[dict[str, Any]] = None,
    ) -> Any:
        result = super()._create_chat_result(response, generation_info=generation_info)
        if not self._is_gemini_endpoint():
            return result

        try:
            response_dict = (
                response
                if isinstance(response, dict)
                else response.model_dump(
                    exclude={"choices": {"__all__": {"message": {"parsed"}}}},
                    warnings=False,
                )
            )
            choices = response_dict.get("choices") or []
            for idx, choice in enumerate(choices):
                if idx >= len(result.generations):
                    break
                raw_tcs = (choice.get("message") or {}).get("tool_calls") or []
                extra_by_id: dict[str, Any] = {}
                extra_by_pos: list[Any] = []
                for tc in raw_tcs:
                    ec = tc.get("extra_content") if isinstance(tc, dict) else None
                    extra_by_pos.append(ec)
                    tc_id = tc.get("id") if isinstance(tc, dict) else None
                    if tc_id and ec is not None:
                        extra_by_id[str(tc_id)] = ec
                if extra_by_id or any(x is not None for x in extra_by_pos):
                    msg = result.generations[idx].message
                    msg.additional_kwargs["_gemini_tool_call_extra_by_id"] = extra_by_id
                    msg.additional_kwargs["_gemini_tool_call_extra_by_pos"] = extra_by_pos
        except Exception:
            pass

        return result

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if not self._is_gemini_endpoint():
            return payload

        raw_messages = input_.to_messages() if hasattr(input_, "to_messages") else list(input_)
        ai_extras: list[tuple[dict[str, Any], list[Any]]] = []
        for m in raw_messages:
            if isinstance(m, AIMessage) and (getattr(m, "tool_calls", None) or m.additional_kwargs.get("tool_calls")):
                ai_extras.append(
                    (
                        dict(m.additional_kwargs.get("_gemini_tool_call_extra_by_id") or {}),
                        list(m.additional_kwargs.get("_gemini_tool_call_extra_by_pos") or []),
                    )
                )

        ai_idx = 0
        for msg_dict in payload.get("messages", []):
            if msg_dict.get("role") == "assistant" and msg_dict.get("tool_calls"):
                by_id, by_pos = ai_extras[ai_idx] if ai_idx < len(ai_extras) else ({}, [])
                ai_idx += 1
                for tc_pos, tc in enumerate(msg_dict["tool_calls"]):
                    if "extra_content" in tc:
                        continue
                    tc_id = str(tc.get("id") or "")
                    ec = by_id.get(tc_id)
                    if ec is None and tc_pos < len(by_pos):
                        ec = by_pos[tc_pos]
                    if ec is not None:
                        tc["extra_content"] = ec
                    elif tc_pos == 0:
                        # Official Gemini sentinel for cross-model failover when prior model had no signature
                        tc["extra_content"] = {
                            "google": {"thought_signature": "skip_thought_signature_validator"}
                        }
        return payload


def build_llm(
    *,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    temperature: float = 0.0,
    max_retries: int = 0,
    timeout: Optional[float] = None,
) -> ChatOpenAI:
    """Create a configured ChatOpenAI instance reading settings from `.env`.

    Supports OpenAI, Gemini (OpenAI-compatible endpoint), Groq, or any
    OpenAI-compatible provider via `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `LLM_MODEL`.
    """
    load_dotenv()
    resolved_api_key = api_key or os.getenv("OPENAI_API_KEY", "").strip()
    resolved_base_url = (
        base_url if base_url is not None else os.getenv("OPENAI_BASE_URL", "").strip()
    )
    resolved_model = (
        model or os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL
    )
    resolved_timeout = (
        timeout if timeout is not None else float(os.getenv("LLM_TIMEOUT", "30"))
    )

    if not resolved_api_key:
        raise ValueError(
            "OPENAI_API_KEY is not set. Configure OPENAI_API_KEY (and optionally "
            "OPENAI_BASE_URL, LLM_MODEL, LLM_FALLBACK_MODELS) in your .env file, "
            "or pass a custom `llm`."
        )

    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "api_key": resolved_api_key,
        "temperature": temperature,
        "max_retries": max_retries,
        "timeout": resolved_timeout,
    }
    if resolved_base_url:
        kwargs["base_url"] = resolved_base_url

    return _GeminiCompatibleChatOpenAI(**kwargs)


class ResilientLLMRouter:
    """Orchestrates retry (2s -> 4s), model fallback, and safe Offline Demo fallback."""

    def __init__(
        self,
        *,
        candidate_models: Optional[Sequence[str]] = None,
        llm_factory: Optional[Callable[[str], Any]] = None,
        explicit_llm: Optional[Any] = None,
        retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
        sleep_fn: Callable[[float], None] = time.sleep,
        offline_llm: Optional[OfflineDemoLLM] = None,
    ) -> None:
        self.explicit_llm = explicit_llm
        self.candidate_models = (
            list(candidate_models)
            if candidate_models is not None
            else ([] if explicit_llm is not None else resolve_candidate_models())
        )
        self.llm_factory = llm_factory or (lambda model_name: build_llm(model=model_name, max_retries=0))
        self.retry_delays = tuple(float(d) for d in retry_delays)
        self.sleep_fn = sleep_fn
        self.offline_llm = offline_llm or OfflineDemoLLM()

        self._active_model_index: int = 0
        self._forced_offline: bool = False
        self._bound_cache: dict[str, Any] = {}

    def _get_bound_model(self, model_name: str, tools: list[Any]) -> Any:
        if model_name not in self._bound_cache:
            raw_llm = self.llm_factory(model_name)
            self._bound_cache[model_name] = raw_llm.bind_tools(tools)
        return self._bound_cache[model_name]

    def _invoke_with_retries(
        self,
        model_label: str,
        runnable: Any,
        messages: Sequence[BaseMessage],
        trace_events: list[str],
    ) -> tuple[Optional[AIMessage], Optional[str]]:
        max_attempts = 1 + len(self.retry_delays)
        last_reason = "unknown error"

        for attempt in range(max_attempts):
            try:
                ai_msg = runnable.invoke(messages)
                if not isinstance(ai_msg, AIMessage):
                    ai_msg = AIMessage(content=str(ai_msg))
                return ai_msg, None
            except Exception as exc:
                last_reason = _format_error_reason(exc)
                if _is_transient_llm_error(exc) and attempt < len(self.retry_delays):
                    delay = self.retry_delays[attempt]
                    trace_events.append(
                        f"[LLM Retry] Model '{model_label}' encountered transient error "
                        f"({last_reason}); retry {attempt + 1}/{len(self.retry_delays)} "
                        f"after {delay:g}s backoff."
                    )
                    if delay > 0:
                        self.sleep_fn(delay)
                    continue
                trace_events.append(
                    f"[LLM Error] Model '{model_label}' failed ({last_reason})."
                )
                return None, last_reason

        return None, last_reason

    def invoke(
        self,
        messages: Sequence[BaseMessage],
        tools: list[Any],
    ) -> tuple[AIMessage, list[str], str]:
        """Invoke the active LLM with retries, model failover, and Offline Demo fallback."""
        trace_events: list[str] = []

        if self._forced_offline:
            ai_msg = self.offline_llm.invoke(messages)
            return ai_msg, trace_events, "offline-demo-mode"

        # Case 1: Caller injected an explicit LLM object (e.g., unit test mock or custom model)
        if self.explicit_llm is not None:
            model_label = getattr(self.explicit_llm, "model_name", None) or getattr(
                self.explicit_llm, "model", type(self.explicit_llm).__name__
            )
            bound = self._bound_cache.get("__explicit__")
            if bound is None:
                bound = self.explicit_llm.bind_tools(tools)
                self._bound_cache["__explicit__"] = bound

            ai_msg, err_reason = self._invoke_with_retries(
                str(model_label), bound, messages, trace_events
            )
            if ai_msg is not None:
                return ai_msg, trace_events, str(model_label)

            self._forced_offline = True
            trace_events.append(
                f"[Offline Fallback] Live LLM '{model_label}' failed ({err_reason}). "
                f"Switched safely to Offline Demo Mode."
            )
            return self.offline_llm.invoke(messages), trace_events, "offline-demo-mode"

        # Case 2: Ordered live candidate models (LLM_MODEL + LLM_FALLBACK_MODELS)
        failures: list[str] = []
        for idx in range(self._active_model_index, len(self.candidate_models)):
            model_name = self.candidate_models[idx]
            try:
                bound = self._get_bound_model(model_name, tools)
            except Exception as exc:
                reason = _format_error_reason(exc)
                failures.append(f"{model_name} ({reason})")
                trace_events.append(
                    f"[LLM Init Error] Could not initialize model '{model_name}' ({reason})."
                )
                continue

            ai_msg, err_reason = self._invoke_with_retries(
                model_name, bound, messages, trace_events
            )
            if ai_msg is not None:
                if idx > self._active_model_index:
                    prev_model = self.candidate_models[self._active_model_index]
                    trace_events.append(
                        f"[LLM Failover] Switched from '{prev_model}' to fallback model '{model_name}'."
                    )
                self._active_model_index = idx
                return ai_msg, trace_events, model_name

            failures.append(f"{model_name} ({err_reason})")
            if idx + 1 < len(self.candidate_models):
                next_model = self.candidate_models[idx + 1]
                trace_events.append(
                    f"[LLM Failover] Model '{model_name}' unavailable; trying fallback model '{next_model}'."
                )

        # All live models failed -> degrade gracefully to Offline Demo Mode
        self._forced_offline = True
        summary_reason = "; ".join(failures) if failures else "no live models configured"
        trace_events.append(
            f"[Offline Fallback] All live LLM models failed ({summary_reason}). "
            f"Switched safely to Offline Demo Mode."
        )
        return self.offline_llm.invoke(messages), trace_events, "offline-demo-mode"


def _extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from an LLM response (handles code fences or extra prose)."""
    if not text:
        return {}
    cleaned = text.strip()

    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass

    # Fallback: locate the outermost JSON object braces
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _dedupe_strings(values: list[str]) -> list[str]:
    """Preserve insertion order while deduplicating strings case-insensitively."""
    result: list[str] = []
    seen: set[str] = set()
    for val in values:
        item = str(val).strip()
        if not item:
            continue
        key = item.lower()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _as_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _extract_profile_stated_preferences(profile_data: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Extract liked/disliked preferences from flexible JSON `users.preferences`."""
    prefs = profile_data.get("preferences")
    liked: list[str] = []
    disliked: list[str] = []

    if isinstance(prefs, list):
        liked.extend(_as_string_list(prefs))
    elif isinstance(prefs, dict):
        for key in ("liked", "positive", "favorites", "interests", "preferred"):
            liked.extend(_as_string_list(prefs.get(key)))
        for key in ("disliked", "negative", "avoid"):
            disliked.extend(_as_string_list(prefs.get(key)))
    return liked, disliked


def build_user_agent_graph(
    *,
    kb: Optional[UserKnowledgeBase] = None,
    llm: Optional[BaseChatModel] = None,
    router: Optional[ResilientLLMRouter] = None,
    max_steps: int = 6,
    retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
):
    """Compile the LangGraph StateGraph for the Hybrid User Agent."""
    store = kb if kb is not None else get_default_kb()
    tools = create_user_agent_tools(kb=store)
    tools_by_name = {t.name: t for t in tools}

    llm_router = router or ResilientLLMRouter(
        explicit_llm=llm,
        retry_delays=retry_delays,
    )

    def agent_decision_node(state: UserAgentState) -> dict[str, Any]:
        step_idx = state.get("step_count", 0) + 1
        trace = list(state.get("reasoning_trace", []))

        ai_msg, router_events, active_model = llm_router.invoke(state["messages"], tools)
        trace.extend(router_events)

        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if tool_calls:
            called_names = [tc.get("name", "unknown") for tc in tool_calls]
            trace.append(
                f"Step {step_idx} [Decision Core | {active_model}]: "
                f"requested tools -> {', '.join(called_names)}."
            )
        else:
            trace.append(
                f"Step {step_idx} [Decision Core | {active_model}]: "
                f"finished tool gathering and produced synthesis."
            )

        return {
            "messages": [ai_msg],
            "reasoning_trace": trace,
            "step_count": step_idx,
        }

    def tool_execution_node(state: UserAgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        tool_outputs = dict(state.get("tool_outputs", {}))
        trace = list(state.get("reasoning_trace", []))
        tool_messages: list[ToolMessage] = []

        for idx, tc in enumerate(tool_calls):
            tool_name = str(tc.get("name", ""))
            tool_args = tc.get("args") or {}
            tool_call_id = str(tc.get("id") or f"call-{tool_name}-{idx}")

            tool_fn = tools_by_name.get(tool_name)
            if tool_fn is None:
                error_payload = {"error": f"Unknown tool: {tool_name}"}
                tool_outputs[tool_name] = error_payload
                trace.append(f"[Tool Error] Unknown tool '{tool_name}'.")
                tool_messages.append(
                    ToolMessage(
                        content=json.dumps(error_payload),
                        tool_call_id=tool_call_id,
                        name=tool_name,
                    )
                )
                continue

            raw_output = tool_fn.invoke(tool_args)
            output_str = (
                raw_output if isinstance(raw_output, str) else json.dumps(raw_output, ensure_ascii=False)
            )
            try:
                parsed_output = json.loads(output_str)
            except json.JSONDecodeError:
                parsed_output = {"raw": output_str}

            tool_outputs[tool_name] = parsed_output

            # Add concise, informative trace line
            if tool_name == "handle_cold_start_check":
                trace.append(
                    f"[Tool: handle_cold_start_check] interactions={parsed_output.get('interaction_count')}, "
                    f"is_cold_start={parsed_output.get('is_cold_start')}."
                )
            elif tool_name == "get_user_profile":
                trace.append(
                    f"[Tool: get_user_profile] found={parsed_output.get('found')}, "
                    f"constraints={len(parsed_output.get('constraints', []))}."
                )
            elif tool_name == "analyze_user_behavior_and_vector":
                trace.append(
                    f"[Tool: analyze_user_behavior_and_vector] vector_dims={len(parsed_output.get('user_vector', {}))}, "
                    f"pos_tags={parsed_output.get('top_positive_tags', [])[:4]}, "
                    f"neg_tags={parsed_output.get('top_negative_tags', [])[:4]}."
                )
            elif tool_name == "retrieve_episodic_memory":
                trace.append(
                    f"[Tool: retrieve_episodic_memory] retrieved={parsed_output.get('count', 0)} episodic note(s)."
                )
            else:
                trace.append(f"[Tool: {tool_name}] executed successfully.")

            tool_messages.append(
                ToolMessage(
                    content=output_str,
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            )

        return {
            "messages": tool_messages,
            "tool_outputs": tool_outputs,
            "reasoning_trace": trace,
        }

    def synthesize_response_node(state: UserAgentState) -> dict[str, Any]:
        req = state["request"]
        tool_outputs = dict(state.get("tool_outputs", {}))
        trace = list(state.get("reasoning_trace", []))

        # Parse final AI message content (if any)
        last_ai_content = ""
        for msg in reversed(state["messages"]):
            if isinstance(msg, AIMessage) and msg.content:
                if isinstance(msg.content, str):
                    last_ai_content = msg.content
                else:
                    last_ai_content = " ".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in msg.content
                    )
                break

        # Authoritative cold-start check
        cold_check = tool_outputs.get("handle_cold_start_check")
        if isinstance(cold_check, dict) and "is_cold_start" in cold_check:
            is_cold_start = bool(cold_check["is_cold_start"])
        else:
            interaction_count = store.count_interactions(req.user_id)
            is_cold_start = interaction_count < COLD_START_MIN_INTERACTIONS
            trace.append(
                f"[Safety Guard] Verified cold-start from SQLite: "
                f"interactions={interaction_count}, is_cold_start={is_cold_start}."
            )

        # Profile data (only merged when use_history=True; stored constraints still read for leak guard)
        profile_data = tool_outputs.get("get_user_profile") or {}
        if not profile_data:
            stored_user = store.get_user(req.user_id)
            if stored_user:
                profile_data = stored_user

        stated_liked, stated_disliked = (
            _extract_profile_stated_preferences(profile_data) if req.use_history else ([], [])
        )
        known_stored_constraints = _as_string_list(profile_data.get("constraints"))
        stored_constraints = known_stored_constraints if req.use_history else []

        # Deterministic Content-Based vector & tags
        behavior_data = tool_outputs.get("analyze_user_behavior_and_vector") or {}
        if req.use_history:
            if not behavior_data and not is_cold_start:
                # Deterministic safety net for warm users if LLM skipped the vector tool
                interactions = store.get_interactions(req.user_id)
                computed = build_user_content_profile(interactions)
                behavior_data = computed.to_dict()
                trace.append(
                    "[Safety Guard] Computed deterministic Content-Based TF-IDF + Time-Decay vector."
                )
            user_vector: dict[str, float] = {
                str(k): float(v) for k, v in (behavior_data.get("user_vector") or {}).items()
            }
            top_pos_tags = _as_string_list(behavior_data.get("top_positive_tags"))
            top_neg_tags = _as_string_list(behavior_data.get("top_negative_tags"))
            behavior_keywords = _as_string_list(behavior_data.get("top_keywords"))
        else:
            user_vector = {}
            top_pos_tags = []
            top_neg_tags = []
            behavior_keywords = []
            trace.append("[Policy] use_history=False: omitted historical user_vector and episodic memory.")

        # Episodic memory notes
        episodic_data = tool_outputs.get("retrieve_episodic_memory") or {}
        if req.use_history:
            episodic_notes = _dedupe_strings(_as_string_list(episodic_data.get("notes")))
        else:
            episodic_notes = []

        # Validate LLM JSON synthesis with strict internal Pydantic schema
        raw_llm_data = _extract_json_object(last_ai_content)
        validated_llm: Optional[LLMSynthesisOutput] = None
        if raw_llm_data:
            try:
                validated_llm = LLMSynthesisOutput.model_validate(raw_llm_data)
            except ValidationError as exc:
                err_summary = "; ".join(
                    f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:3]
                )
                trace.append(
                    f"[Validation Error] LLM output failed LLMSynthesisOutput schema validation "
                    f"({err_summary}). Falling back safely to deterministic synthesis."
                )
        else:
            trace.append(
                "[Validation Error] LLM did not return a valid JSON object. "
                "Falling back safely to deterministic synthesis."
            )

        if validated_llm is None:
            validated_llm = _build_safe_fallback_synthesis(
                req,
                is_cold_start=is_cold_start,
                behavior_data=behavior_data,
                stored_constraints=stored_constraints,
                stated_liked=stated_liked,
                stated_disliked=stated_disliked,
                trace=trace,
            )

        # Post-validate constraints: separate soft preferences and resolve historical conflicts
        hard_constraints, demoted_soft_pos, demoted_soft_neg = _post_validate_constraints(
            llm_output=validated_llm,
            stored_constraints=known_stored_constraints,
            query=req.query,
            use_history=req.use_history,
            trace=trace,
        )

        if req.use_history:
            long_term_preferences = _dedupe_strings(
                [*validated_llm.long_term_preferences, *top_pos_tags, *stated_liked]
            )
            negative_preferences = _dedupe_strings(
                [*validated_llm.negative_preferences, *demoted_soft_neg, *top_neg_tags, *stated_disliked]
            )
        else:
            long_term_preferences = []
            negative_preferences = _dedupe_strings(
                [*validated_llm.negative_preferences, *demoted_soft_neg]
            )

        short_term_preferences = _dedupe_strings(
            [*validated_llm.short_term_preferences, *demoted_soft_pos]
        )
        top_keywords = _dedupe_strings(
            [*validated_llm.top_keywords, *behavior_keywords, *short_term_preferences]
        )[:12]

        profile_summary = validated_llm.profile_summary

        reasoning_summary = validated_llm.reasoning_summary
        if reasoning_summary:
            trace.append(f"[Synthesis] {reasoning_summary}")

        response = UserAgentResponse(
            request_id=req.request_id,
            user_id=req.user_id,
            is_cold_start=is_cold_start,
            profile_summary=profile_summary,
            long_term_preferences=long_term_preferences,
            short_term_preferences=short_term_preferences,
            negative_preferences=negative_preferences,
            hard_constraints=hard_constraints,
            user_vector=user_vector,
            top_keywords=top_keywords,
            episodic_notes=episodic_notes,
            reasoning_trace=trace,
        )

        return {
            "reasoning_trace": trace,
            "final_response": response,
        }

    def route_after_decision(state: UserAgentState) -> str:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        if tool_calls and state.get("step_count", 0) < max_steps:
            return "tools"
        return "synthesize"

    graph = StateGraph(UserAgentState)
    graph.add_node("agent", agent_decision_node)
    graph.add_node("tools", tool_execution_node)
    graph.add_node("synthesize", synthesize_response_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_decision,
        {
            "tools": "tools",
            "synthesize": "synthesize",
        },
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("synthesize", END)

    return graph.compile()


def run_user_agent(
    request: UserAgentRequest,
    *,
    kb: Optional[UserKnowledgeBase] = None,
    llm: Optional[BaseChatModel] = None,
    router: Optional[ResilientLLMRouter] = None,
    max_steps: int = 6,
    retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
) -> UserAgentResponse:
    """Primary entry point for the Manager Agent to invoke the Hybrid User Agent."""
    compiled_graph = build_user_agent_graph(
        kb=kb,
        llm=llm,
        router=router,
        max_steps=max_steps,
        retry_delays=retry_delays,
    )

    user_prompt = (
        f"Incoming UserAgentRequest:\n"
        f"- request_id: {request.request_id}\n"
        f"- user_id: {request.user_id}\n"
        f"- session_id: {request.session_id}\n"
        f"- use_history: {request.use_history}\n"
        f"- query: {request.query}\n\n"
        f"Follow the decision policy, call the necessary tools, and return the final synthesis JSON."
    )

    initial_state: UserAgentState = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ],
        "request": request,
        "tool_outputs": {},
        "reasoning_trace": [
            f"[Input] Received request_id={request.request_id} for user_id={request.user_id} "
            f"(use_history={request.use_history})."
        ],
        "step_count": 0,
        "final_response": None,
    }

    final_state = compiled_graph.invoke(initial_state)
    response = final_state.get("final_response")
    if not isinstance(response, UserAgentResponse):
        raise RuntimeError("User Agent graph failed to produce a valid UserAgentResponse.")
    return response


def update_user_feedback(
    event: FeedbackEvent,
    *,
    kb: Optional[UserKnowledgeBase] = None,
) -> dict[str, Any]:
    """Primary entry point for the Feedback Agent to update SQLite + ChromaDB user memory."""
    store = kb if kb is not None else get_default_kb()
    return store.record_feedback(event)
