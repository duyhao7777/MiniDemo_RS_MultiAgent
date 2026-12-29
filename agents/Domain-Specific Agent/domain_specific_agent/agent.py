"""Generic Deterministic Domain-Specific Agent (Rule-based + Pluggable Strategy)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from .constraints import ConstraintEngine
from .knowledge import (
    DEFAULT_DOMAIN_DIR,
    DomainKnowledge,
    contains_phrase as contains,
    normalize_text as normalize,
)
from .schemas import (
    CandidateItem,
    DomainPlan,
    DomainResult,
    DomainRule as Rule,
    Evidence,
    RefinedItem,
    StructuredConstraint,
    adapt_candidates,
)
from .strategies import BaseDomainStrategy, resolve_strategy

DEFAULT_DOMAIN = DEFAULT_DOMAIN_DIR


@dataclass(frozen=True)
class Refinement:
    """Backward-compatible lightweight refinement output for legacy callers."""

    domain: str
    version: str
    active_rules: tuple[str, ...]
    items: tuple[RefinedItem, ...]

    def ranked_products(self) -> list[Any]:
        return [replace(item.original, score=item.adjusted_score) for item in self.items]

    def notes_by_id(self) -> dict[str, list[str]]:
        return {
            item.product_id: [
                f"{ev.rule_id}: {ev.status}"
                + (f" ({ev.field}: {ev.phrase})" if ev.field else "")
                for ev in item.evidence
            ]
            for item in self.items
        }


class DomainSpecificAgent:
    """Domain-independent deterministic Domain-Specific Agent.

    Loads any domain configuration by name (e.g. `domain="all_beauty"`) or path,
    resolves its strategy via STRATEGY_REGISTRY (or accepts an injected `strategy`),
    and runs evidence -> constraints -> scoring -> transformation.
    """

    def __init__(
        self,
        domain_path: str | Path = DEFAULT_DOMAIN,
        *,
        domain: str | Path | None = None,
        strategy: BaseDomainStrategy | None = None,
    ):
        target = domain if domain is not None else domain_path
        self.knowledge = DomainKnowledge(target)
        self.domain = self.knowledge.domain
        self.version = self.knowledge.version
        self.max_adjustment = self.knowledge.max_adjustment
        self.rules = self.knowledge.rules
        self.strategy: BaseDomainStrategy = (
            strategy
            if strategy is not None
            else resolve_strategy(self.knowledge.config.strategy, self.knowledge)
        )
        self.constraint_engine = ConstraintEngine(self.knowledge)

    def _active(self, keywords: str) -> tuple[Rule, ...]:
        plan = self.constraint_engine.build_deterministic_plan(keywords)
        pos_ids: list[str] = []
        for c in plan.criteria:
            if c.polarity == "positive" and c.rule_id not in pos_ids:
                pos_ids.append(c.rule_id)
        return tuple(self.knowledge.rules_by_id[rid] for rid in pos_ids)

    def _evidence(self, rule: Rule, product: Any) -> Evidence:
        if isinstance(product, CandidateItem):
            rec = product
        else:
            rec = CandidateItem(
                item_id=str(
                    getattr(product, "item_id", None) or getattr(product, "product_id", "TMP")
                ),
                title=str(getattr(product, "title", "") or ""),
                description=str(getattr(product, "description", "") or ""),
                category=str(getattr(product, "category", "") or ""),
                product_type=str(getattr(product, "product_type", "") or ""),
                attributes=dict(
                    getattr(product, "attributes", None)
                    or getattr(product, "structured_attributes", None)
                    or {}
                ),
                metadata=dict(getattr(product, "metadata", None) or {}),
            )
        ptype = self.knowledge.detect_product_type(rec)
        return self.strategy.extract_evidence((rule,), rec, ptype)[0]

    def refine(self, ranked: Iterable[Any], query: Any) -> Refinement:
        """Backward-compatible bounded reranking on positive rules."""
        keywords = query if isinstance(query, str) else getattr(query, "keywords", "")
        rules = self._active(keywords or "")
        records = adapt_candidates(ranked)
        results: list[RefinedItem] = []
        for rec in records:
            ptype = self.knowledge.detect_product_type(rec)
            evidence = self.strategy.extract_evidence(rules, rec, ptype)
            signed = sum(
                {"catalog_claim": 1, "conflicting_claim": -1}.get(e.status, 0)
                for e in evidence
            )
            delta = self.max_adjustment * signed / len(rules) if rules else 0.0
            adjusted = min(1.0, max(0.0, rec.base_score + delta))
            results.append(
                RefinedItem(
                    product_id=rec.item_id,
                    base_score=rec.base_score,
                    adjusted_score=adjusted,
                    evidence=evidence,
                    original=rec.original,
                    detected_product_type=ptype,
                )
            )
        if rules:
            results.sort(key=lambda item: -item.adjusted_score)
        return Refinement(
            self.domain,
            self.version,
            tuple(r.id for r in rules),
            tuple(results),
        )

    def prepare_eligible_items(
        self,
        records: list[CandidateItem],
        plan: DomainPlan,
        enforce_hard_constraints: bool = True,
        enable_domain_scoring: bool = True,
    ) -> tuple[list[RefinedItem], list[dict[str, Any]]]:
        """Run strategy evidence extraction -> constraint evaluation -> scoring."""
        rules_to_check = tuple(
            self.knowledge.rules_by_id[rid]
            for rid in plan.active_rule_ids
            if rid in self.knowledge.rules_by_id
        )
        if plan.mode == "product_comparison" and not rules_to_check:
            default_attrs = self.knowledge.config.default_comparison_attributes or tuple(
                r.id for r in self.knowledge.rules[:3]
            )
            rules_to_check = tuple(
                self.knowledge.rules_by_id[rid]
                for rid in default_attrs
                if rid in self.knowledge.rules_by_id
            )

        eligible_pairs: list[tuple[CandidateItem, tuple[Evidence, ...], str]] = []
        rejections: list[dict[str, Any]] = []

        for rec in records:
            ptype = self.knowledge.detect_product_type(rec)
            ev = self.strategy.extract_evidence(rules_to_check, rec, ptype)
            ev_map = {e.rule_id: e for e in ev}
            check = self.strategy.evaluate_constraints(
                item=rec,
                plan=plan,
                evidence_by_rule=ev_map,
                detected_product_type=ptype,
                enforce_hard_constraints=enforce_hard_constraints,
            )
            if not check.eligible:
                rejections.append(
                    {
                        "item_id": rec.item_id,
                        "product_id": rec.item_id,
                        "detected_product_type": ptype,
                        "reasons": list(check.rejection_reasons),
                    }
                )
                continue
            eligible_pairs.append((rec, ev, ptype))

        ranked = self.strategy.score_items(
            eligible_pairs=eligible_pairs,
            plan=plan,
            enable_domain_scoring=enable_domain_scoring,
        )
        return ranked, rejections

    def execute_plan(
        self,
        records: list[CandidateItem],
        plan: DomainPlan,
        top_k: int = 5,
        enforce_hard_constraints: bool = True,
        enable_domain_scoring: bool = True,
        execution_mode: str = "rule_based",
        llm_calls: int = 0,
        fallback_used: bool = False,
        warnings: tuple[str, ...] = (),
    ) -> DomainResult:
        items_by_id = {r.item_id: r for r in records}
        ranked, rejections = self.prepare_eligible_items(
            records=records,
            plan=plan,
            enforce_hard_constraints=enforce_hard_constraints,
            enable_domain_scoring=enable_domain_scoring,
        )
        transformed = self.strategy.transform(plan, ranked, items_by_id, top_k)
        status = _determine_status(
            plan=plan,
            candidate_count=len(records),
            eligible_count=len(ranked),
            selected_count=len(transformed.items),
            top_k=top_k,
        )
        result = DomainResult(
            domain=self.domain,
            domain_version=self.version,
            mode=plan.mode,
            status=status,
            requested_product_types=plan.requested_product_types,
            active_rules=plan.active_rule_ids,
            hard_constraints=tuple(
                c.to_dict() for c in plan.criteria if c.priority == "required"
            )
            + tuple(
                sc.to_dict() for sc in plan.structured_constraints if sc.priority == "required"
            ),
            soft_preferences=tuple(
                c.to_dict() for c in plan.criteria if c.priority == "preferred"
            ),
            exclusions=tuple(
                c.to_dict()
                for c in plan.criteria
                if c.priority == "exclude" or c.polarity == "negative"
            )
            + tuple(
                sc.to_dict() for sc in plan.structured_constraints if sc.priority == "exclude"
            ),
            unsupported_criteria=plan.unsupported_criteria,
            candidate_count=len(records),
            eligible_count=len(ranked),
            selected_count=len(transformed.items),
            items=transformed.items,
            groups=transformed.groups,
            transformation=transformed.transformation,
            comparison=transformed.comparison,
            rejection_summary=tuple(rejections),
            llm_calls=llm_calls,
            execution_mode=execution_mode,
            fallback_used=fallback_used,
            warnings=warnings,
        )
        extra_warnings = self.strategy.validate_result(result, plan, items_by_id)
        if extra_warnings:
            return replace(result, warnings=result.warnings + extra_warnings)
        return result

    def refine_full(
        self,
        ranked: Iterable[Any],
        query: Any,
        top_k: int = 5,
        raw_query: str | None = None,
        structured_constraints: Iterable[StructuredConstraint] = (),
        enforce_hard_constraints: bool = True,
        enable_domain_scoring: bool = True,
    ) -> DomainResult:
        """Full v2 generic pipeline returning structured DomainResult."""
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        query_text = (
            raw_query.strip()
            if raw_query is not None
            else (query if isinstance(query, str) else getattr(query, "keywords", "") or "").strip()
        )
        records = adapt_candidates(ranked)
        plan = self.constraint_engine.build_deterministic_plan(
            query_text, structured_constraints=tuple(structured_constraints)
        )
        if not records:
            return DomainResult(
                domain=self.domain,
                domain_version=self.version,
                mode=plan.mode,
                status="no_match",
                requested_product_types=plan.requested_product_types,
                active_rules=plan.active_rule_ids,
                candidate_count=0,
                eligible_count=0,
                selected_count=0,
                items=(),
                groups=(),
                transformation={"type": plan.mode},
                llm_calls=0,
                execution_mode="rule_based",
            )
        return self.execute_plan(
            records=records,
            plan=plan,
            top_k=top_k,
            enforce_hard_constraints=enforce_hard_constraints,
            enable_domain_scoring=enable_domain_scoring,
            execution_mode="rule_based",
        )


def _determine_status(
    plan: DomainPlan,
    candidate_count: int,
    eligible_count: int,
    selected_count: int,
    top_k: int,
) -> str:
    if plan.unsupported_criteria and not plan.criteria and not plan.requested_product_types:
        return "unsupported_criteria"
    if plan.ambiguous_terms and not plan.criteria and not plan.requested_product_types and not plan.structured_constraints:
        return "ambiguous_request"
    if candidate_count == 0 or eligible_count == 0 or selected_count == 0:
        return "no_match"
    if selected_count < min(top_k, candidate_count):
        return "insufficient_matches"
    return "success"
