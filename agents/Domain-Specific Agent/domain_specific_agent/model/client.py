"""Model setup: stdlib GeminiClient, offline MockLLM, and Config-based builder."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from domain_specific_agent.config import MISSING_API_KEY_MESSAGE, Config
from domain_specific_agent.gemini_client import GeminiClient, GeminiError


class LLM(Protocol):
    """Minimal JSON-structured LLM interface used by the harness and agent."""

    def generate_json(self, system: str, payload: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]: ...


class MockLLM:
    """Deterministic offline MockLLM for contract and harness testing (NOT real Gemini)."""

    def __init__(self, domain: str | Path = "all_beauty") -> None:
        from domain_specific_agent.constraints import ConstraintEngine
        from domain_specific_agent.knowledge import DomainKnowledge

        self.model = "mock"
        self._knowledge = DomainKnowledge(domain)
        self._constraint_engine = ConstraintEngine(self._knowledge)

    def generate_json(
        self,
        system: str,
        payload: dict[str, Any],
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        if "available_criteria" in payload:
            plan = self._constraint_engine.build_deterministic_plan(payload["query"])
            return {
                "mode": plan.mode,
                "product_types": list(plan.requested_product_types),
                "categories": list(plan.requested_categories),
                "criteria": [c.to_dict() for c in plan.criteria],
                "unsupported_criteria": list(plan.unsupported_criteria),
            }

        cands = payload["candidates"][: payload["target_count"]]
        selected_ids = [c["id"] for c in cands]
        groups: list[dict[str, Any]] = []
        if payload.get("mode") == "category_groups":
            grouped: dict[str, list[str]] = {}
            for c in cands:
                grouped.setdefault(c["category"], []).append(c["id"])
            groups = [{"category": cat, "product_ids": ids} for cat, ids in grouped.items()]
        return {"selected_ids": selected_ids, "groups": groups}


def build_model(config: Config, *, mock: bool = False) -> Any:
    """Build either the offline MockLLM or the live GeminiClient from Config."""
    if mock:
        return MockLLM(domain=config.domain)
    if not config.api_key:
        raise GeminiError(MISSING_API_KEY_MESSAGE)
    return GeminiClient(model=config.model or None, api_key=config.api_key)
