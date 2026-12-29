"""Deterministic domain tools invoked by the AgentHarness (all writes go through Sandbox)."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from domain_specific_agent.agent import DomainSpecificAgent
from domain_specific_agent.schemas import CandidateItem, DomainPlan, DomainResult
from domain_specific_agent.tools.sandbox import Sandbox

REFINED_DIR = "refined"


def refined_output_path(domain: str, query: str, top_k: int, mode: str = "") -> str:
    """Stable hashed workspace path for a domain refinement artifact."""
    payload = json.dumps([domain, query.strip(), top_k, mode], ensure_ascii=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"{REFINED_DIR}/{digest}.json"


@dataclass(frozen=True)
class ToolSpec:
    """Lightweight stdlib tool definition matching the Item Agent tool contract."""

    name: str
    description: str
    fn: Callable[..., Any]

    def invoke(self, args: dict[str, Any]) -> Any:
        return self.fn(**args)


def build_domain_tools(engine: DomainSpecificAgent, workspace: Path) -> list[ToolSpec]:
    """Build deterministic domain tools bound to one engine and one Sandbox."""
    sandbox = Sandbox(workspace)

    def lookup_domain_knowledge() -> dict[str, Any]:
        k = engine.knowledge
        return {
            "domain_id": k.domain,
            "display_name": k.config.display_name,
            "version": k.version,
            "strategy": k.config.strategy,
            "supported_modes": list(k.config.supported_modes),
            "rule_ids": [r.id for r in k.rules],
            "product_types": [pt.id for pt in k.product_types],
        }

    def evaluate_and_score_candidates(
        records: list[CandidateItem],
        plan: DomainPlan,
        enforce_hard_constraints: bool = True,
        enable_domain_scoring: bool = True,
    ) -> dict[str, Any]:
        eligible, rejections = engine.prepare_eligible_items(
            records=records,
            plan=plan,
            enforce_hard_constraints=enforce_hard_constraints,
            enable_domain_scoring=enable_domain_scoring,
        )
        return {
            "eligible": eligible,
            "rejections": rejections,
            "eligible_count": len(eligible),
            "rejected_count": len(rejections),
        }

    def write_refined_result(
        result: DomainResult,
        query: str,
        top_k: int,
    ) -> dict[str, Any]:
        out_path = refined_output_path(result.domain, query, top_k, result.mode)
        payload = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
        sandbox.write_text(out_path, payload)
        return {
            "output_path": out_path,
            "domain": result.domain,
            "mode": result.mode,
            "status": result.status,
            "selected_count": result.selected_count,
        }

    return [
        ToolSpec(
            name="lookup_domain_knowledge",
            description="Inspect loaded domain configuration, supported modes, rules, and taxonomy.",
            fn=lookup_domain_knowledge,
        ),
        ToolSpec(
            name="evaluate_and_score_candidates",
            description="Run deterministic evidence extraction, hard/soft constraint filtering, and domain scoring.",
            fn=evaluate_and_score_candidates,
        ),
        ToolSpec(
            name="write_refined_result",
            description="Write the validated DomainResult JSON artifact into workspace/refined/<hash>.json.",
            fn=write_refined_result,
        ),
    ]
