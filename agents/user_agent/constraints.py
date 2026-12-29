"""Phase 1 constraint filtering, hard/soft preference separation, and fallback synthesis.

Handles bilingual Vietnamese (with and without diacritics) and English queries,
preserving exact comparison operators, numeric values, and currencies without
currency conversion.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Sequence

from agents.user_agent.schemas import LLMSynthesisOutput, UserAgentRequest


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


def _extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from an LLM response (handles code fences or extra prose)."""
    if not text:
        return {}
    cleaned = text.strip()

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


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


def _dedupe_normalized_keywords(values: Sequence[str]) -> list[str]:
    """Deduplicate keywords using accent-stripped, lowercase, whitespace-collapsed keys.

    Preserves the first-seen display form (e.g. keeps `"tối giản"` and drops `"toi gian"`).
    """
    result: list[str] = []
    seen: set[str] = set()
    for val in values:
        item = " ".join(str(val).strip().split())
        if not item:
            continue
        key = _strip_vietnamese_diacritics(item)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _is_history_relevant_to_query(
    query: str,
    behavior_tags: Sequence[str],
    recent_items: Sequence[dict[str, Any]],
) -> bool:
    """Check whether the user's historical domain overlaps with the current query."""
    query_tokens = _tokenize_content_words(query)
    if not query_tokens:
        return False

    history_tokens: set[str] = set()
    for tag in behavior_tags:
        history_tokens |= _tokenize_content_words(str(tag))
    for item in recent_items:
        history_tokens |= _tokenize_content_words(str(item.get("item_name", "")))
        for tag in item.get("item_tags", []):
            history_tokens |= _tokenize_content_words(str(tag))

    if query_tokens & history_tokens:
        return True

    norm_query = _strip_vietnamese_diacritics(query)
    domain_equivalents = {
        "movie": ({"movie", "film", "cinema", "watch", "documentary", "series"}, ("xem phim", "phim ")),
        "peripheral": (
            {"keyboard", "mouse", "headset", "headphone", "headphones", "peripheral", "peripherals", "chuot"},
            ("ban phim", "tai nghe"),
        ),
        "home": ({"kitchen", "kitchenware", "home", "bedding", "ceramic", "bamboo"}, ("nha bep", "do gia dung")),
    }
    for vocab, phrases in domain_equivalents.values():
        query_matches = bool(query_tokens & vocab) or any(p in norm_query for p in phrases)
        history_matches = bool(history_tokens & vocab)
        if query_matches and history_matches:
            return True
    return False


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
    history_in_query_domain = _is_history_relevant_to_query(query, behavior_tags, recent_items)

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
    history_relevant = req.use_history and _is_history_relevant_to_query(
        req.query,
        [*top_pos_tags, *stated_liked],
        recent_items,
    )
    top_keywords = _dedupe_normalized_keywords(
        [*query_tokens, *(top_pos_tags[:4] if history_relevant else [])]
    )[:10]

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
