"""Generic Domain-Independent Constraint Engine & Rule-based Query Planner."""
from __future__ import annotations

import re
from typing import Any

from .knowledge import DomainKnowledge, contains_phrase, normalize_text
from .schemas import (
    CandidateItem,
    ConstraintEvaluation,
    DomainCriterion,
    DomainPlan,
    Evidence,
    StructuredConstraint,
)

HARD_MARKERS: tuple[str, ...] = (
    "must be",
    "must have",
    "only",
    "strictly",
    "required",
    "has to be",
    "need a",
    "need an",
    "without",
    "must not",
)
SOFT_MARKERS: tuple[str, ...] = (
    "preferably",
    "prefer",
    "ideally",
    "nice to have",
    "would like",
    "if possible",
)
EXCLUSION_PREFIXES: tuple[str, ...] = (
    "do not want",
    "don t want",
    "dont want",
    "avoid",
    "not",
    "non",
    "no",
    "without",
    "never",
)
COMPARE_MARKERS: tuple[str, ...] = ("compare", "comparison", "versus", "vs", "difference between")
GROUP_MARKERS: tuple[str, ...] = ("group by", "grouped", "by category", "collection across", "organize by")


def _split_clauses(query_text: str) -> list[str]:
    parts = re.split(r"\b(?:but|however|while)\b|[,;]", query_text, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip()]


def _lookup_field(item: CandidateItem, field_name: str) -> Any:
    if field_name in item.attributes:
        return item.attributes[field_name]
    if field_name in item.metadata:
        return item.metadata[field_name]
    if hasattr(item, field_name):
        val = getattr(item, field_name)
        return val if val != "" else None
    return None


def evaluate_structured_constraint(
    item: CandidateItem, constraint: StructuredConstraint
) -> bool | None:
    """Evaluate a generic typed operator on CandidateItem.

    Returns True (satisfied), False (violated), or None (missing value).
    Missing value is never treated as satisfied for a hard constraint.
    """
    val = _lookup_field(item, constraint.field)
    op = constraint.operator
    target = constraint.value

    if op == "exists":
        return val is not None and val != "" and val != [] and val != {}
    if val is None:
        return None

    if op == "equals":
        if isinstance(val, str) and isinstance(target, str):
            return normalize_text(val) == normalize_text(target)
        return val == target
    if op == "not_equals":
        if isinstance(val, str) and isinstance(target, str):
            return normalize_text(val) != normalize_text(target)
        return val != target
    if op == "contains":
        if isinstance(val, (list, tuple, set)):
            return target in val
        return contains_phrase(normalize_text(str(val)), str(target))
    if op == "not_contains":
        if isinstance(val, (list, tuple, set)):
            return target not in val
        return not contains_phrase(normalize_text(str(val)), str(target))
    if op == "in":
        if not isinstance(target, (list, tuple, set)):
            return False
        if isinstance(val, str):
            return normalize_text(val) in {normalize_text(str(t)) for t in target}
        return val in target
    if op == "greater_than":
        try:
            return float(val) > float(target)
        except (TypeError, ValueError):
            return None
    if op == "less_than":
        try:
            return float(val) < float(target)
        except (TypeError, ValueError):
            return None
    if op == "range":
        if not isinstance(target, (list, tuple)) or len(target) != 2:
            raise ValueError("range constraint value must be a [min, max] pair")
        try:
            num = float(val)
            low, high = target
            if low is not None and num < float(low):
                return False
            if high is not None and num > float(high):
                return False
            return True
        except (TypeError, ValueError):
            return None
    raise ValueError(f"Unsupported constraint operator: {op!r}")


class ConstraintEngine:
    """Generic deterministic query planner and hard-constraint/exclusion evaluator."""

    def __init__(self, knowledge: DomainKnowledge):
        self.knowledge = knowledge

    def detect_mode(self, query_text: str) -> str:
        norm = normalize_text(query_text)
        supported = set(self.knowledge.config.supported_modes)
        if "product_comparison" in supported and any(
            contains_phrase(norm, m) for m in COMPARE_MARKERS
        ):
            return "product_comparison"
        if "category_groups" in supported and any(
            contains_phrase(norm, m) for m in GROUP_MARKERS
        ):
            return "category_groups"
        return "shortlist"

    def build_deterministic_plan(
        self,
        query_text: str,
        structured_constraints: tuple[StructuredConstraint, ...] = (),
    ) -> DomainPlan:
        norm_full = normalize_text(query_text)
        mode = self.detect_mode(query_text)
        requested_types = self.knowledge.extract_query_product_types(query_text)
        requested_cats = self.knowledge.extract_query_categories(query_text)

        criteria: list[DomainCriterion] = []
        seen_keys: set[tuple[str, str | None]] = set()

        for clause in _split_clauses(query_text):
            clause_norm = normalize_text(clause)
            clause_types = self.knowledge.extract_query_product_types(clause)
            scoped_type = (
                clause_types[0]
                if len(clause_types) == 1 and len(requested_types) > 1
                else None
            )
            clause_is_soft = any(contains_phrase(clause_norm, m) for m in SOFT_MARKERS)
            clause_is_hard = any(contains_phrase(clause_norm, m) for m in HARD_MARKERS)

            for rule in self.knowledge.rules:
                matched_alias: str | None = None
                for alias in sorted(rule.query, key=lambda s: len(normalize_text(s)), reverse=True):
                    if contains_phrase(clause_norm, alias):
                        matched_alias = alias
                        break
                if matched_alias is None:
                    continue

                if not rule.is_absence_rule:
                    explicitly_excluded = any(
                        contains_phrase(clause_norm, f"{pref} {matched_alias}")
                        for pref in EXCLUSION_PREFIXES
                    ) or any(contains_phrase(clause_norm, neg) for neg in rule.conflict)
                else:
                    explicitly_excluded = contains_phrase(
                        clause_norm, f"not {matched_alias}"
                    ) or contains_phrase(clause_norm, f"non {matched_alias}")

                key = (rule.id, scoped_type)
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                if explicitly_excluded:
                    criteria.append(
                        DomainCriterion(
                            rule_id=rule.id,
                            polarity="negative",
                            priority="exclude",
                            query_quote=matched_alias,
                            target_product_type=scoped_type,
                        )
                    )
                else:
                    idx = clause_norm.find(normalize_text(matched_alias))
                    before_window = clause_norm[max(0, idx - 32) : idx]
                    local_soft = any(m in before_window for m in SOFT_MARKERS)
                    local_hard = any(m in before_window for m in HARD_MARKERS)
                    if local_soft:
                        priority = "preferred"
                    elif local_hard or (clause_is_hard and not clause_is_soft):
                        priority = "required"
                    else:
                        priority = "preferred"

                    criteria.append(
                        DomainCriterion(
                            rule_id=rule.id,
                            polarity="positive",
                            priority=priority,
                            query_quote=matched_alias,
                            target_product_type=scoped_type,
                        )
                    )

        unsupported = tuple(
            hint
            for hint in self.knowledge.config.unsupported_hints
            if contains_phrase(norm_full, hint)
        )
        ambiguous: list[str] = []
        if (
            norm_full
            and not criteria
            and not requested_types
            and not requested_cats
            and not structured_constraints
            and mode == "shortlist"
        ):
            ambiguous.append("no_recognized_domain_terms")

        return DomainPlan(
            mode=mode,
            requested_product_types=requested_types,
            requested_categories=requested_cats,
            criteria=tuple(criteria),
            structured_constraints=structured_constraints,
            unsupported_criteria=unsupported,
            ambiguous_terms=tuple(ambiguous),
        )

    def evaluate_candidate(
        self,
        item: CandidateItem,
        plan: DomainPlan,
        evidence_by_rule: dict[str, Evidence],
        detected_product_type: str,
        enforce_hard_constraints: bool = True,
    ) -> ConstraintEvaluation:
        hard_passed: list[str] = []
        hard_failed: list[str] = []
        exclusions_violated: list[str] = []
        rejection_reasons: list[str] = []

        # 1. Product type check when user explicitly requests specific product type(s)
        product_type_matched = True
        if plan.requested_product_types and plan.mode in ("shortlist", "product_comparison"):
            if detected_product_type:
                product_type_matched = detected_product_type in set(plan.requested_product_types)
            else:
                product_type_matched = False
            if enforce_hard_constraints and not product_type_matched:
                rejection_reasons.append(
                    f"product_type_mismatch: expected {list(plan.requested_product_types)}, "
                    f"got '{detected_product_type or 'unknown'}'"
                )

        # 2. Rule-based criteria (hard required + exclusions)
        for crit in plan.criteria:
            if (
                crit.target_product_type
                and detected_product_type
                and crit.target_product_type != detected_product_type
            ):
                continue

            ev = evidence_by_rule.get(crit.rule_id)
            status = ev.status if ev is not None else "unknown"

            if crit.priority == "exclude" or crit.polarity == "negative":
                if status == "catalog_claim":
                    exclusions_violated.append(crit.rule_id)
                    if enforce_hard_constraints:
                        rejection_reasons.append(
                            f"exclusion_violated: item claims '{crit.rule_id}'"
                        )
            elif crit.priority == "required":
                if status == "catalog_claim":
                    hard_passed.append(crit.rule_id)
                else:
                    hard_failed.append(crit.rule_id)
                    if enforce_hard_constraints:
                        rejection_reasons.append(
                            f"hard_constraint_failed: '{crit.rule_id}' status is '{status}'"
                        )

        # 3. Generic structured attribute/metadata constraints
        for sc in plan.structured_constraints:
            res = evaluate_structured_constraint(item, sc)
            label = f"{sc.field} {sc.operator} {sc.value}"
            if sc.priority == "required":
                if res is True:
                    hard_passed.append(label)
                else:
                    hard_failed.append(label)
                    if enforce_hard_constraints:
                        reason_state = "missing" if res is None else "violated"
                        rejection_reasons.append(
                            f"structured_constraint_{reason_state}: {label}"
                        )
            elif sc.priority == "exclude" and res is True:
                exclusions_violated.append(label)
                if enforce_hard_constraints:
                    rejection_reasons.append(f"structured_exclusion_violated: {label}")

        return ConstraintEvaluation(
            item_id=item.item_id,
            eligible=len(rejection_reasons) == 0,
            product_type_matched=product_type_matched,
            rejection_reasons=tuple(rejection_reasons),
            hard_passed=tuple(hard_passed),
            hard_failed=tuple(hard_failed),
            exclusions_violated=tuple(exclusions_violated),
        )

