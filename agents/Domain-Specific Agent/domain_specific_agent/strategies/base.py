"""Abstract Domain Strategy interface (Strategy Pattern for Domain Independence)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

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


@dataclass(frozen=True)
class TransformationOutput:
    """Flexible domain transformation payload returned by strategy.transform()."""

    items: tuple[RefinedItem, ...]
    groups: tuple[dict[str, Any], ...] = ()
    comparison: dict[str, Any] | None = None
    transformation: dict[str, Any] = field(default_factory=dict)


class BaseDomainStrategy(ABC):
    """Abstract Strategy interface separating domain-specific behavior from Generic Core."""

    def __init__(self, knowledge: DomainKnowledge):
        self.knowledge = knowledge

    @abstractmethod
    def extract_evidence(
        self,
        rules: tuple[DomainRule, ...],
        item: CandidateItem,
        detected_product_type: str,
    ) -> tuple[Evidence, ...]:
        """Extract traceable evidence for a candidate item."""

    @abstractmethod
    def evaluate_constraints(
        self,
        item: CandidateItem,
        plan: DomainPlan,
        evidence_by_rule: dict[str, Evidence],
        detected_product_type: str,
        enforce_hard_constraints: bool = True,
    ) -> ConstraintEvaluation:
        """Evaluate hard constraints, exclusions, and product-type eligibility."""

    @abstractmethod
    def score_items(
        self,
        eligible_pairs: list[tuple[CandidateItem, tuple[Evidence, ...], str]],
        plan: DomainPlan,
        enable_domain_scoring: bool = True,
    ) -> list[RefinedItem]:
        """Compute domain scores and return stably reranked items."""

    @abstractmethod
    def transform(
        self,
        plan: DomainPlan,
        ranked_items: list[RefinedItem],
        items_by_id: dict[str, CandidateItem],
        top_k: int,
    ) -> TransformationOutput:
        """Transform ranked candidates into mode-specific output structure."""

    @abstractmethod
    def validate_result(
        self,
        result: DomainResult,
        plan: DomainPlan,
        items_by_id: dict[str, CandidateItem],
    ) -> tuple[str, ...]:
        """Run domain-specific post-validation checks; return warnings or raise ContractError."""

