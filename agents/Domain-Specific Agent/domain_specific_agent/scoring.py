"""Generic Configurable Domain Scoring and Reranking Engine."""
from __future__ import annotations

from .knowledge import DomainKnowledge
from .schemas import (
    CandidateItem,
    DomainPlan,
    Evidence,
    RefinedItem,
    ScoreBreakdown,
)


class DomainScoringEngine:
    """Computes bounded, explainable domain scores in [0, 1] from domain scoring.json."""

    def __init__(self, knowledge: DomainKnowledge):
        self.knowledge = knowledge
        self.policy = knowledge.scoring_policy

    def score_candidate(
        self,
        item: CandidateItem,
        plan: DomainPlan,
        evidence_tuple: tuple[Evidence, ...],
        detected_product_type: str,
        enable_domain_scoring: bool = True,
    ) -> RefinedItem:
        base = float(item.base_score)
        ev_by_rule = {e.rule_id: e for e in evidence_tuple}

        matched: list[str] = []
        conflicting: list[str] = []
        unknown: list[str] = []

        applicable_weight_sum = 0.0
        pos_weight_sum = 0.0
        pref_weight_sum = 0.0
        conflict_weight_sum = 0.0

        for crit in plan.criteria:
            if (
                crit.target_product_type
                and detected_product_type
                and crit.target_product_type != detected_product_type
            ):
                continue
            rule = self.knowledge.rules_by_id.get(crit.rule_id)
            if rule is None:
                continue
            ev = ev_by_rule.get(crit.rule_id)
            status = ev.status if ev is not None else "unknown"
            if status == "not_applicable":
                continue

            w = max(0.1, float(rule.default_weight))
            applicable_weight_sum += w

            if crit.polarity == "positive":
                if status == "catalog_claim":
                    matched.append(crit.rule_id)
                    mult = (
                        self.policy.required_bonus_multiplier
                        if crit.priority == "required"
                        else self.policy.preferred_bonus_multiplier
                    )
                    pos_weight_sum += w
                    pref_weight_sum += w * mult
                elif status == "conflicting_claim":
                    conflicting.append(crit.rule_id)
                    conflict_weight_sum += w
                else:
                    unknown.append(crit.rule_id)
            else:
                if status == "conflicting_claim":
                    matched.append(f"not_{crit.rule_id}")
                    pos_weight_sum += w
                    pref_weight_sum += w * self.policy.preferred_bonus_multiplier
                elif status == "catalog_claim":
                    conflicting.append(crit.rule_id)
                    conflict_weight_sum += w
                else:
                    unknown.append(crit.rule_id)

        ptype_rel = 0.0
        if plan.requested_product_types and plan.mode in ("shortlist", "product_comparison"):
            if detected_product_type and detected_product_type in set(plan.requested_product_types):
                ptype_rel = self.policy.product_type_bonus
            else:
                ptype_rel = -self.policy.product_type_mismatch_penalty

        if not enable_domain_scoring or (applicable_weight_sum == 0.0 and ptype_rel == 0.0):
            attr_score = 0.0
            pref_score = 0.0
            conflict_pen = 0.0
            final_score = min(1.0, max(0.0, base))
        else:
            attr_score = (
                pos_weight_sum / applicable_weight_sum if applicable_weight_sum > 0 else 0.0
            )
            pref_score = (
                self.policy.max_adjustment * (pref_weight_sum / applicable_weight_sum)
                if applicable_weight_sum > 0
                else 0.0
            )
            conflict_pen = (
                self.policy.conflict_penalty_weight * (conflict_weight_sum / applicable_weight_sum)
                if applicable_weight_sum > 0
                else 0.0
            )
            final_score = min(1.0, max(0.0, base + pref_score - conflict_pen + ptype_rel))

        breakdown = ScoreBreakdown(
            base_score=base,
            product_type_relevance=ptype_rel,
            attribute_match_score=attr_score,
            preference_score=pref_score,
            conflict_penalty=conflict_pen,
            domain_score=final_score,
            final_score=final_score,
        )

        reason_parts: list[str] = []
        if detected_product_type and detected_product_type in set(plan.requested_product_types):
            reason_parts.append(f"matches product type '{detected_product_type}'")
        if matched:
            reason_parts.append(f"catalog claims: {', '.join(matched)}")
        if conflicting:
            reason_parts.append(f"conflicting claims: {', '.join(conflicting)}")
        if unknown and not matched:
            reason_parts.append(f"unverified attributes: {', '.join(unknown)}")
        if not reason_parts:
            reason_parts.append("preserved base relevance score")

        return RefinedItem(
            product_id=item.item_id,
            base_score=base,
            adjusted_score=final_score,
            evidence=evidence_tuple,
            original=item.original,
            detected_product_type=detected_product_type,
            score_breakdown=breakdown,
            matched_criteria=tuple(matched),
            conflicting_criteria=tuple(conflicting),
            unknown_criteria=tuple(unknown),
            selection_reason="; ".join(reason_parts),
        )

    def rerank(
        self,
        items: list[RefinedItem],
        has_applicable_domain_signal: bool,
    ) -> list[RefinedItem]:
        """Stable reranking: preserves original order on ties or when no domain signal applies."""
        if not has_applicable_domain_signal:
            return list(items)
        return sorted(items, key=lambda x: -x.adjusted_score)

