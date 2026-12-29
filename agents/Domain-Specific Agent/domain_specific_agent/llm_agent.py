"""Domain-Independent Bounded Hybrid LLM Agent (max 2 Gemini calls per request).

Supports both direct `refine(...)` and full Model + Harness `run_with_harness(...)`.
Prompts and schemas are generated dynamically from the loaded DomainConfig via `prompts/`.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

from .agent import DomainSpecificAgent, _determine_status
from .config import Config, FallbackPolicy
from .gemini_client import GeminiError
from .guardrails import Guardrails
from .harness import AgentHarness
from .knowledge import DEFAULT_DOMAIN_DIR
from .model import LLM
from .prompts import (
    SYNTH_SCHEMA,
    build_plan_prompt,
    build_plan_schema,
    build_synth_prompt,
)
from .schemas import (
    DomainAgentRunResult,
    DomainPlan,
    DomainResult,
    StructuredConstraint,
    adapt_candidates,
)
from .strategies import BaseDomainStrategy
from .validation import (
    ContractError,
    validate_plan_response,
    validate_synthesis_response,
)


class GeminiDomainAgent:
    """Domain-independent Hybrid LLM + Deterministic Tools Agent (max 2 LLM calls)."""

    def __init__(
        self,
        llm: LLM,
        domain_path: str | Path = DEFAULT_DOMAIN_DIR,
        candidate_limit: int = 20,
        *,
        domain: str | Path | None = None,
        strategy: BaseDomainStrategy | None = None,
        fallback_policy: FallbackPolicy = "strict",
        config: Config | None = None,
        guardrails: Guardrails | None = None,
    ):
        if not 1 <= candidate_limit <= 50:
            raise ValueError("candidate_limit must be 1..50")
        if fallback_policy not in ("strict", "rule_based_fallback"):
            raise ValueError("fallback_policy must be 'strict' or 'rule_based_fallback'")
        self.llm = llm
        target_domain = domain if domain is not None else (config.domain if config is not None else domain_path)
        self.engine = DomainSpecificAgent(
            domain_path=target_domain, strategy=strategy
        )
        self.knowledge = self.engine  # Backward-compatible attribute alias
        self.candidate_limit = candidate_limit
        self.fallback_policy = fallback_policy
        self.config = config or Config(
            domain=target_domain,
            candidate_limit=candidate_limit,
            fallback_policy=fallback_policy,
        )
        self.harness = AgentHarness(
            engine=self.engine,
            config=self.config,
            model=self.llm,
            guardrails=guardrails,
        )

    def run_with_harness(
        self,
        ranked: Iterable[Any],
        query: Any,
        *,
        top_k: int = 5,
        raw_query: str | None = None,
        structured_constraints: Iterable[StructuredConstraint] = (),
        enforce_hard_constraints: bool = True,
        enable_domain_scoring: bool = True,
        use_llm: bool = True,
    ) -> DomainAgentRunResult:
        """Run the full Model + Harness loop with guardrails, JSONL trace, and code verification."""
        return self.harness.run_refinement(
            ranked=ranked,
            query=query,
            top_k=top_k,
            raw_query=raw_query,
            structured_constraints=structured_constraints,
            enforce_hard_constraints=enforce_hard_constraints,
            enable_domain_scoring=enable_domain_scoring,
            use_llm=use_llm,
        )

    def _plan(self, query_text: str) -> DomainPlan:
        k = self.engine.knowledge
        payload = {
            "query": query_text,
            "domain": k.domain,
            "domain_display_name": k.config.display_name,
            "supported_modes": list(k.config.supported_modes),
            "available_product_types": [
                {"id": pt.id, "category": pt.category} for pt in k.product_types
            ],
            "available_criteria": [
                {
                    "rule_id": r.id,
                    "label": r.label,
                    "aliases": list(r.query),
                    "is_absence_rule": r.is_absence_rule,
                }
                for r in k.rules
            ],
        }
        raw = self.llm.generate_json(
            build_plan_prompt(k),
            payload,
            build_plan_schema(k.config.supported_modes),
        )
        return validate_plan_response(raw=raw, query_text=query_text, knowledge=k)

    def refine(
        self,
        ranked: Iterable[Any],
        query: Any,
        top_k: int = 5,
        raw_query: str | None = None,
        structured_constraints: Iterable[StructuredConstraint] = (),
        enforce_hard_constraints: bool = True,
        enable_domain_scoring: bool = True,
    ) -> DomainResult:
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or not 1 <= top_k <= self.candidate_limit
        ):
            raise ValueError("top_k must be between 1 and candidate_limit")

        if raw_query is not None:
            query_text = raw_query.strip()
        else:
            query_text = (
                query if isinstance(query, str) else getattr(query, "keywords", "") or ""
            ).strip()
        if len(query_text) > 2000:
            raise ValueError("Query too long")

        records = adapt_candidates(ranked)
        extra_sc = tuple(structured_constraints)
        if not records:
            return DomainResult(
                domain=self.engine.domain,
                domain_version=self.engine.version,
                mode="shortlist",
                status="no_match",
                active_rules=(),
                items=(),
                groups=(),
                candidate_count=0,
                eligible_count=0,
                selected_count=0,
                transformation={"type": "shortlist", "item_ids": []},
                llm_calls=0,
                execution_mode="gemini_bounded",
            )

        llm_calls = 0
        try:
            # Call #1: LLM Domain Planning
            plan = self._plan(query_text)
            if extra_sc:
                plan = replace(plan, structured_constraints=extra_sc)
            llm_calls += 1

            # Deterministic Local Tools: Evidence -> Hard Constraints -> Scoring
            items_by_id = {r.item_id: r for r in records}
            eligible_ranked, rejections = self.engine.prepare_eligible_items(
                records=records,
                plan=plan,
                enforce_hard_constraints=enforce_hard_constraints,
                enable_domain_scoring=enable_domain_scoring,
            )

            hard_c = tuple(c.to_dict() for c in plan.criteria if c.priority == "required") + tuple(
                sc.to_dict() for sc in plan.structured_constraints if sc.priority == "required"
            )
            soft_p = tuple(c.to_dict() for c in plan.criteria if c.priority == "preferred")
            excl = tuple(
                c.to_dict()
                for c in plan.criteria
                if c.priority == "exclude" or c.polarity == "negative"
            ) + tuple(
                sc.to_dict() for sc in plan.structured_constraints if sc.priority == "exclude"
            )

            if not eligible_ranked:
                return DomainResult(
                    domain=self.engine.domain,
                    domain_version=self.engine.version,
                    mode=plan.mode,
                    status="no_match",
                    requested_product_types=plan.requested_product_types,
                    active_rules=plan.active_rule_ids,
                    hard_constraints=hard_c,
                    soft_preferences=soft_p,
                    exclusions=excl,
                    unsupported_criteria=plan.unsupported_criteria,
                    candidate_count=len(records),
                    eligible_count=0,
                    selected_count=0,
                    items=(),
                    groups=(),
                    transformation={"type": plan.mode},
                    rejection_summary=tuple(rejections),
                    llm_calls=llm_calls,
                    execution_mode="gemini_bounded",
                )

            # Call #2: LLM Synthesis on top eligible candidates
            pool = eligible_ranked[: self.candidate_limit]
            target = min(top_k, len(pool))
            synth_records = [
                {
                    "id": x.item_id,
                    "title": items_by_id[x.item_id].title[:250],
                    "category": items_by_id[x.item_id].category,
                    "product_type": x.detected_product_type,
                    "base_score": round(x.base_score, 5),
                    "domain_score": round(x.adjusted_score, 5),
                    "evidence": [
                        {
                            "rule_id": e.rule_id,
                            "status": e.status,
                            "field": e.field,
                            "phrase": e.phrase,
                        }
                        for e in x.evidence
                    ],
                }
                for x in pool
            ]
            raw_synth = self.llm.generate_json(
                build_synth_prompt(self.engine.knowledge),
                {
                    "query": query_text,
                    "domain": self.engine.domain,
                    "mode": plan.mode,
                    "criteria": list(plan.active_rule_ids),
                    "target_count": target,
                    "candidates": synth_records,
                },
                SYNTH_SCHEMA,
            )
            llm_calls += 1

            chosen, groups = validate_synthesis_response(
                raw=raw_synth,
                eligible_pool=pool,
                items_by_id=items_by_id,
                target_count=target,
                mode=plan.mode,
                knowledge=self.engine.knowledge,
            )

            # Apply strategy transformation for comparison / structured payload
            comparison_out = None
            if plan.mode == "product_comparison":
                t_out = self.engine.strategy.transform(
                    plan, list(chosen), items_by_id, target
                )
                comparison_out = t_out.comparison
                transformation_payload = t_out.transformation
            elif plan.mode == "category_groups":
                transformation_payload = {"type": "category_groups", "groups": list(groups)}
            else:
                transformation_payload = {
                    "type": "shortlist",
                    "item_ids": [x.item_id for x in chosen],
                }

            status = _determine_status(
                plan=plan,
                candidate_count=len(records),
                eligible_count=len(eligible_ranked),
                selected_count=len(chosen),
                top_k=top_k,
            )
            result = DomainResult(
                domain=self.engine.domain,
                domain_version=self.engine.version,
                mode=plan.mode,
                status=status,
                requested_product_types=plan.requested_product_types,
                active_rules=plan.active_rule_ids,
                hard_constraints=hard_c,
                soft_preferences=soft_p,
                exclusions=excl,
                unsupported_criteria=plan.unsupported_criteria,
                candidate_count=len(records),
                eligible_count=len(eligible_ranked),
                selected_count=len(chosen),
                items=chosen,
                groups=groups,
                transformation=transformation_payload,
                comparison=comparison_out,
                rejection_summary=tuple(rejections),
                llm_calls=llm_calls,
                execution_mode="gemini_bounded",
            )
            extra_warnings = self.engine.strategy.validate_result(result, plan, items_by_id)
            if extra_warnings:
                return replace(result, warnings=result.warnings + extra_warnings)
            return result

        except (GeminiError, ContractError) as exc:
            if self.fallback_policy == "strict":
                raise
            plan_fb = self.engine.constraint_engine.build_deterministic_plan(
                query_text, structured_constraints=extra_sc
            )
            return self.engine.execute_plan(
                records=records,
                plan=plan_fb,
                top_k=top_k,
                enforce_hard_constraints=enforce_hard_constraints,
                enable_domain_scoring=enable_domain_scoring,
                execution_mode="rule_based_fallback",
                llm_calls=llm_calls,
                fallback_used=True,
                warnings=(f"fallback_triggered: {exc}",),
            )
