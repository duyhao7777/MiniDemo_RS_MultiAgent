"""Generic LLM Planning & Synthesis Output Validator (Hallucination & Contract Control)."""
from __future__ import annotations

from typing import Any

from .constraints import EXCLUSION_PREFIXES
from .knowledge import DomainKnowledge, contains_phrase, normalize_text
from .schemas import (
    CandidateItem,
    DomainCriterion,
    DomainPlan,
    RefinedItem,
)


class ContractError(ValueError):
    """Raised when an LLM response violates the domain agent contract."""


def _is_semantically_grounded(rule_id: str, quote: str, knowledge: DomainKnowledge) -> bool:
    """Verify query_quote semantically relates to rule_id (reject unrelated substrings)."""
    rule = knowledge.rules_by_id[rule_id]
    q_norm = normalize_text(quote)
    if not q_norm:
        return False

    candidate_phrases = (rule.label, *rule.query, *rule.evidence, *rule.conflict)
    for phrase in candidate_phrases:
        p_norm = normalize_text(phrase)
        if p_norm and (p_norm in q_norm or q_norm in p_norm):
            return True

    stop = {"for", "not", "non", "free", "without", "the", "and", "with"}
    rule_tokens = {
        tok
        for phrase in (rule.id.replace("_", " "), rule.label, *rule.query)
        for tok in normalize_text(phrase).split()
        if len(tok) >= 3 and tok not in stop
    }
    quote_tokens = {tok for tok in q_norm.split() if len(tok) >= 3 and tok not in stop}
    return bool(rule_tokens & quote_tokens)


def validate_plan_response(
    raw: Any,
    query_text: str,
    knowledge: DomainKnowledge,
) -> DomainPlan:
    """Validate LLM planning JSON against domain config, rules, taxonomy, and query grounding."""
    if not isinstance(raw, dict):
        raise ContractError("Invalid planning response: expected JSON object")

    mode = raw.get("mode")
    if mode not in knowledge.config.supported_modes:
        raise ContractError(
            f"Unsupported mode {mode!r} for domain '{knowledge.domain}' "
            f"(supported: {list(knowledge.config.supported_modes)})"
        )

    raw_criteria = raw.get("criteria")
    if not isinstance(raw_criteria, list):
        raise ContractError("Invalid planning response: criteria must be a list")

    norm_query = normalize_text(query_text)
    criteria: list[DomainCriterion] = []
    seen_keys: set[tuple[str, str | None]] = set()

    for element in raw_criteria:
        if not isinstance(element, dict):
            raise ContractError("Invalid criterion: expected object")
        rule_id = element.get("rule_id")
        quote = element.get("query_quote")
        if (
            not isinstance(rule_id, str)
            or rule_id not in knowledge.rules_by_id
            or not isinstance(quote, str)
            or not quote.strip()
        ):
            raise ContractError("Unknown rule or empty quote")

        if quote.casefold() not in query_text.casefold() and not contains_phrase(norm_query, quote):
            raise ContractError("Planning quote not found in user query")

        if not _is_semantically_grounded(rule_id, quote, knowledge):
            raise ContractError(f"Irrelevant query_quote {quote!r} for rule '{rule_id}'")

        polarity = str(element.get("polarity") or "positive").strip().lower()
        if polarity not in ("positive", "negative"):
            raise ContractError(f"Invalid polarity: {polarity!r}")

        priority = str(
            element.get("priority") or ("exclude" if polarity == "negative" else "preferred")
        ).strip().lower()
        if priority not in ("required", "preferred", "exclude"):
            raise ContractError(f"Invalid priority: {priority!r}")

        rule = knowledge.rules_by_id[rule_id]
        if polarity == "positive":
            if rule.is_absence_rule:
                explicitly_negated = any(
                    contains_phrase(norm_query, f"{prefix} {alias}")
                    for prefix in ("not", "non")
                    for alias in rule.query
                )
            else:
                explicitly_negated = any(
                    contains_phrase(norm_query, f"{prefix} {alias}")
                    for prefix in EXCLUSION_PREFIXES
                    for alias in rule.query
                ) or any(contains_phrase(norm_query, neg) for neg in rule.conflict)
            if explicitly_negated:
                raise ContractError("Positive criterion contradicted by user query")

        raw_target_pt = element.get("target_product_type")
        target_pt = (
            knowledge.normalize_product_type(str(raw_target_pt))
            if raw_target_pt
            else None
        )

        key = (rule_id, target_pt)
        if key not in seen_keys:
            seen_keys.add(key)
            criteria.append(
                DomainCriterion(
                    rule_id=rule_id,
                    polarity=polarity,  # type: ignore[arg-type]
                    priority=priority,  # type: ignore[arg-type]
                    query_quote=quote.strip(),
                    target_product_type=target_pt or None,
                )
            )

    raw_ptypes = raw.get("product_types") or []
    if not isinstance(raw_ptypes, list):
        raise ContractError("product_types must be a list")
    ptypes: list[str] = []
    for pt in raw_ptypes:
        if isinstance(pt, str) and pt.strip():
            norm_pt = knowledge.normalize_product_type(pt)
            if norm_pt in knowledge.product_types_by_id and norm_pt not in ptypes:
                ptypes.append(norm_pt)
    for det_pt in knowledge.extract_query_product_types(query_text):
        if det_pt not in ptypes:
            ptypes.append(det_pt)

    raw_cats = raw.get("categories") or []
    cats = tuple(
        knowledge.normalize_category(str(c))
        for c in (raw_cats if isinstance(raw_cats, list) else [])
        if str(c).strip()
    ) or knowledge.extract_query_categories(query_text)

    unsupported = tuple(
        str(x).strip()
        for x in (raw.get("unsupported_criteria") or [])
        if isinstance(x, str) and x.strip()
    )

    return DomainPlan(
        mode=mode,
        requested_product_types=tuple(ptypes),
        requested_categories=cats,
        criteria=tuple(criteria),
        unsupported_criteria=unsupported,
    )


def validate_synthesis_response(
    raw: Any,
    eligible_pool: list[RefinedItem],
    items_by_id: dict[str, CandidateItem],
    target_count: int,
    mode: str,
    knowledge: DomainKnowledge,
) -> tuple[tuple[RefinedItem, ...], tuple[dict[str, Any], ...]]:
    """Strictly validate LLM synthesis output against eligible pool and mode contract."""
    if not isinstance(raw, dict):
        raise ContractError("Expected synthesis object")

    selected = raw.get("selected_ids")
    groups = raw.get("groups")
    if not isinstance(selected, list) or any(not isinstance(x, str) for x in selected):
        raise ContractError("Invalid selected IDs")

    if len(selected) != target_count or len(set(selected)) != target_count:
        raise ContractError("Selected count/uniqueness mismatch")

    known = {x.product_id: x for x in eligible_pool}
    if any(x not in known for x in selected):
        raise ContractError("Unknown or ineligible candidate ID in synthesis")

    if not isinstance(groups, list):
        raise ContractError("Invalid groups")

    if mode != "category_groups" and groups:
        raise ContractError(f"Mode '{mode}' must not return category groups")

    if mode == "category_groups":
        all_grouped: list[str] = []
        labels: set[str] = set()
        for group in groups:
            if not isinstance(group, dict):
                raise ContractError("Invalid group")
            label, ids = group.get("category"), group.get("product_ids")
            if (
                not isinstance(label, str)
                or label in labels
                or not isinstance(ids, list)
                or not ids
            ):
                raise ContractError("Invalid category group")
            labels.add(label)
            norm_label = knowledge.normalize_category(label).casefold()
            for iid in ids:
                if not isinstance(iid, str) or iid not in selected:
                    raise ContractError("Group category/ID mismatch")
                actual_cat = knowledge.normalize_category(
                    items_by_id[iid].category
                ).casefold()
                if actual_cat != norm_label:
                    raise ContractError("Group category/ID mismatch")
                all_grouped.append(iid)
        if sorted(all_grouped) != sorted(selected):
            raise ContractError("Groups must partition selected IDs exactly")

    safe_groups = tuple(
        {"category": g["category"], "product_ids": list(g["product_ids"])}
        for g in groups
    )
    return tuple(known[x] for x in selected), safe_groups
