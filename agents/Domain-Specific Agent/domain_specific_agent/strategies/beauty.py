"""All_Beauty Proof-of-Concept Strategy (thin specialization of DefaultDomainStrategy)."""
from __future__ import annotations

from domain_specific_agent.schemas import CandidateItem, DomainPlan, DomainResult, RefinedItem
from domain_specific_agent.strategies.base import TransformationOutput
from domain_specific_agent.strategies.default import DefaultDomainStrategy, register_strategy


class BeautyDomainStrategy(DefaultDomainStrategy):
    """Adds only All_Beauty-specific safety disclaimers without duplicating generic logic."""

    def transform(
        self,
        plan: DomainPlan,
        ranked_items: list[RefinedItem],
        items_by_id: dict[str, CandidateItem],
        top_k: int,
    ) -> TransformationOutput:
        base_out = super().transform(plan, ranked_items, items_by_id, top_k)
        if plan.mode == "product_comparison" and base_out.comparison is not None:
            policy = self.knowledge.config.safety_policy
            if policy:
                comp = dict(base_out.comparison)
                comp["safety_note"] = policy
                trans = dict(base_out.transformation)
                trans["safety_note"] = policy
                return TransformationOutput(
                    items=base_out.items,
                    groups=base_out.groups,
                    comparison=comp,
                    transformation=trans,
                )
        return base_out

    def validate_result(
        self,
        result: DomainResult,
        plan: DomainPlan,
        items_by_id: dict[str, CandidateItem],
    ) -> tuple[str, ...]:
        warnings = list(super().validate_result(result, plan, items_by_id))
        # Flag if any selected item relies on unverified formulation claims
        if any(
            e.status == "unknown"
            and self.knowledge.rules_by_id.get(e.rule_id) is not None
            and self.knowledge.rules_by_id[e.rule_id].attribute_type == "formulation"
            for item in result.items
            for e in item.evidence
        ):
            warnings.append(
                "unverified_formulation_attributes: unknown status is not proof of absence or safety"
            )
        return tuple(warnings)


register_strategy("beauty", BeautyDomainStrategy)

