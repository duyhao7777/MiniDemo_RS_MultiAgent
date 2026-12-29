"""DefaultDomainStrategy (100% generic) and Strategy Registry."""
from __future__ import annotations

from typing import Any, Callable

from domain_specific_agent.constraints import ConstraintEngine
from domain_specific_agent.evidence import DomainEvidenceEngine
from domain_specific_agent.knowledge import DomainKnowledge
from domain_specific_agent.schemas import (
    CandidateItem,
    ConstraintEvaluation,
    DomainPlan,
    DomainResult,
    DomainRule,
    Evidence,
    RefinedItem,
)
from domain_specific_agent.scoring import DomainScoringEngine
from domain_specific_agent.strategies.base import BaseDomainStrategy, TransformationOutput


class DefaultDomainStrategy(BaseDomainStrategy):
    """Domain-independent default strategy reusable across any configured domain."""

    def __init__(self, knowledge: DomainKnowledge):
        super().__init__(knowledge)
        self.evidence_engine = DomainEvidenceEngine(knowledge)
        self.constraint_engine = ConstraintEngine(knowledge)
        self.scoring_engine = DomainScoringEngine(knowledge)

    def extract_evidence(
        self,
        rules: tuple[DomainRule, ...],
        item: CandidateItem,
        detected_product_type: str,
    ) -> tuple[Evidence, ...]:
        return self.evidence_engine.evaluate_all(rules, item, detected_product_type)

    def evaluate_constraints(
        self,
        item: CandidateItem,
        plan: DomainPlan,
        evidence_by_rule: dict[str, Evidence],
        detected_product_type: str,
        enforce_hard_constraints: bool = True,
    ) -> ConstraintEvaluation:
        return self.constraint_engine.evaluate_candidate(
            item=item,
            plan=plan,
            evidence_by_rule=evidence_by_rule,
            detected_product_type=detected_product_type,
            enforce_hard_constraints=enforce_hard_constraints,
        )

    def score_items(
        self,
        eligible_pairs: list[tuple[CandidateItem, tuple[Evidence, ...], str]],
        plan: DomainPlan,
        enable_domain_scoring: bool = True,
    ) -> list[RefinedItem]:
        scored = [
            self.scoring_engine.score_candidate(
                item=item,
                plan=plan,
                evidence_tuple=ev,
                detected_product_type=ptype,
                enable_domain_scoring=enable_domain_scoring,
            )
            for item, ev, ptype in eligible_pairs
        ]
        has_signal = bool(plan.criteria or plan.requested_product_types)
        return self.scoring_engine.rerank(
            scored, has_applicable_domain_signal=has_signal and enable_domain_scoring
        )

    def transform(
        self,
        plan: DomainPlan,
        ranked_items: list[RefinedItem],
        items_by_id: dict[str, CandidateItem],
        top_k: int,
    ) -> TransformationOutput:
        if plan.mode == "category_groups":
            return self._transform_category_groups(ranked_items, items_by_id, top_k)
        if plan.mode == "product_comparison":
            return self._transform_comparison(plan, ranked_items, items_by_id, top_k)
        selected = tuple(ranked_items[:top_k])
        return TransformationOutput(
            items=selected,
            transformation={
                "type": "shortlist",
                "item_ids": [x.item_id for x in selected],
            },
        )

    def _transform_category_groups(
        self,
        ranked_items: list[RefinedItem],
        items_by_id: dict[str, CandidateItem],
        top_k: int,
    ) -> TransformationOutput:
        selected = tuple(ranked_items[:top_k])
        grouped: dict[str, list[str]] = {}
        for item in selected:
            cand = items_by_id[item.item_id]
            cat = self.knowledge.normalize_category(cand.category) or cand.category or "Other"
            grouped.setdefault(cat, []).append(item.item_id)
        groups = tuple(
            {"category": cat, "product_ids": ids} for cat, ids in grouped.items()
        )
        return TransformationOutput(
            items=selected,
            groups=groups,
            transformation={"type": "category_groups", "groups": list(groups)},
        )

    def _transform_comparison(
        self,
        plan: DomainPlan,
        ranked_items: list[RefinedItem],
        items_by_id: dict[str, CandidateItem],
        top_k: int,
    ) -> TransformationOutput:
        selected = tuple(ranked_items[:top_k])
        requested_attrs = list(plan.active_rule_ids)
        if not requested_attrs:
            requested_attrs = list(self.knowledge.config.default_comparison_attributes)
        if not requested_attrs:
            requested_attrs = [r.id for r in self.knowledge.rules[:3]]

        rows: list[dict[str, Any]] = []
        for item in selected:
            cand = items_by_id[item.item_id]
            ev_map = {e.rule_id: e for e in item.evidence}
            matching: list[str] = []
            conflicting: list[str] = []
            unknown: list[str] = []
            evidence_details: dict[str, dict[str, Any]] = {}
            for attr in requested_attrs:
                ev = ev_map.get(attr)
                status = ev.status if ev is not None else "unknown"
                evidence_details[attr] = (
                    ev.to_dict()
                    if ev is not None
                    else {
                        "rule_id": attr,
                        "status": "unknown",
                        "field": None,
                        "source_field": None,
                        "phrase": None,
                        "matched_phrase": None,
                        "source_snippet": None,
                        "evidence_type": "no_catalog_claim",
                    }
                )
                if status == "catalog_claim":
                    matching.append(attr)
                elif status == "conflicting_claim":
                    conflicting.append(attr)
                elif status != "not_applicable":
                    unknown.append(attr)
            rows.append(
                {
                    "item_id": item.item_id,
                    "product_id": item.item_id,
                    "title": cand.title,
                    "category": cand.category,
                    "product_type": item.detected_product_type,
                    "base_score": round(item.base_score, 5),
                    "final_score": round(item.adjusted_score, 5),
                    "matching_attributes": matching,
                    "conflicting_attributes": conflicting,
                    "unknown_attributes": unknown,
                    "evidence": evidence_details,
                }
            )

        comparison = {
            "item_ids": [x.item_id for x in selected],
            "product_ids": [x.item_id for x in selected],
            "requested_attributes": requested_attrs,
            "items": rows,
        }
        return TransformationOutput(
            items=selected,
            comparison=comparison,
            transformation={"type": "product_comparison", **comparison},
        )

    def validate_result(
        self,
        result: DomainResult,
        plan: DomainPlan,
        items_by_id: dict[str, CandidateItem],
    ) -> tuple[str, ...]:
        warnings: list[str] = []
        if plan.unsupported_criteria:
            warnings.append(
                f"unsupported_criteria_detected: {', '.join(plan.unsupported_criteria)}"
            )
        return tuple(warnings)


StrategyFactory = Callable[[DomainKnowledge], BaseDomainStrategy]
STRATEGY_REGISTRY: dict[str, StrategyFactory] = {
    "default": DefaultDomainStrategy,
}


def register_strategy(name: str, factory: StrategyFactory) -> None:
    """Register a custom domain strategy by name without modifying core code."""
    clean = name.strip().lower()
    if not clean:
        raise ValueError("Strategy name cannot be empty")
    STRATEGY_REGISTRY[clean] = factory


def resolve_strategy(name: str, knowledge: DomainKnowledge) -> BaseDomainStrategy:
    """Instantiate a registered strategy by name; fail explicitly if unknown."""
    clean = (name or "default").strip().lower()
    factory = STRATEGY_REGISTRY.get(clean)
    if factory is None:
        raise ValueError(
            f"Unknown domain strategy: {name!r}. Registered: {sorted(STRATEGY_REGISTRY)}"
        )
    return factory(knowledge)
