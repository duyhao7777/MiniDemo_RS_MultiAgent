"""Domain-independent core schemas and input adapters."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Iterable, Literal

VerifyFn = Callable[[], tuple[bool, str]]


class TerminationReason(str, Enum):
    """Stop reasons for the bounded Model + Harness loop."""

    COMPLETED = "completed"
    MAX_STEPS = "max_steps"
    BUDGET_EXHAUSTED = "budget_exhausted"
    LOOP_DETECTED = "loop_detected"
    STUCK = "stuck"
    NEEDS_HUMAN = "needs_human"
    ERROR = "error"


@dataclass(frozen=True)
class ToolObservation:
    """Normalized JSON observation returned after each tool call."""

    ok: bool
    tool: str
    result: Any = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "tool": self.tool,
            "result": self.result,
            "error": self.error,
        }


@dataclass(frozen=True)
class FinalAnswer:
    """Structured final summary validated after completion check passes."""

    answer: str
    evidence: tuple[str, ...] = ()
    files_written: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "evidence": list(self.evidence),
            "files_written": list(self.files_written),
        }


@dataclass(frozen=True)
class AgentResult:
    """Result of one harness run: stop reason, final answer, and runtime metrics."""

    reason: TerminationReason
    detail: str = ""
    answer: FinalAnswer | None = None
    steps: int = 0
    tool_calls: int = 0
    llm_calls: int = 0
    elapsed_s: float = 0.0
    trace_path: str = ""
    run_id: str = ""

    @property
    def completed(self) -> bool:
        return self.reason is TerminationReason.COMPLETED

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason.value,
            "detail": self.detail,
            "answer": self.answer.to_dict() if self.answer is not None else None,
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "llm_calls": self.llm_calls,
            "elapsed_s": self.elapsed_s,
            "trace_path": self.trace_path,
            "run_id": self.run_id,
        }


@dataclass(frozen=True)
class DomainAgentRunResult:
    """Harness run result combined with the verified DomainResult payload."""

    run: AgentResult
    result: "DomainResult | None" = None
    output_path: str = ""

    @property
    def completed(self) -> bool:
        return self.run.completed and self.result is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run": self.run.to_dict(),
            "output_path": self.output_path,
            "result": self.result.to_dict() if self.result is not None else None,
        }

Polarity = Literal["positive", "negative"]
Priority = Literal["required", "preferred", "exclude"]
ConstraintOperator = Literal[
    "equals",
    "not_equals",
    "contains",
    "not_contains",
    "in",
    "greater_than",
    "less_than",
    "range",
    "exists",
]

CORE_SUPPORTED_MODES: tuple[str, ...] = (
    "shortlist",
    "category_groups",
    "product_comparison",
)


@dataclass(frozen=True)
class CandidateItem:
    """Generic domain-independent item representation with flexible attributes & metadata."""

    item_id: str
    title: str
    description: str = ""
    category: str = ""
    product_type: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    base_score: float = 0.5
    original: Any = None

    @property
    def product_id(self) -> str:
        """Backward-compatible alias for item_id."""
        return self.item_id


# Backward-compatible alias
ProductRecord = CandidateItem


@dataclass(frozen=True)
class DomainConfig:
    """Top-level configuration loaded from domain.json."""

    domain_id: str
    display_name: str
    version: str = "1.0"
    strategy: str = "default"
    description: str = ""
    supported_modes: tuple[str, ...] = CORE_SUPPORTED_MODES
    default_comparison_attributes: tuple[str, ...] = ()
    safety_policy: str = ""
    unsupported_hints: tuple[str, ...] = ()


@dataclass(frozen=True)
class DomainRule:
    """Generic versioned domain attribute rule."""

    id: str
    label: str
    query: tuple[str, ...]
    evidence: tuple[str, ...]
    conflict: tuple[str, ...]
    categories: tuple[str, ...] = ()
    description: str = ""
    attribute_type: str = "property"
    applicable_product_types: tuple[str, ...] = ()
    false_positive_patterns: tuple[str, ...] = ()
    default_weight: float = 1.0
    is_absence_rule: bool = False

    @property
    def query_aliases(self) -> tuple[str, ...]:
        return self.query

    @property
    def positive_evidence(self) -> tuple[str, ...]:
        return self.evidence

    @property
    def negative_evidence(self) -> tuple[str, ...]:
        return self.conflict

    @property
    def applicable_categories(self) -> tuple[str, ...]:
        return self.categories


@dataclass(frozen=True)
class StructuredConstraint:
    """Reusable generic attribute/metadata constraint supporting 9 typed operators."""

    field: str
    operator: ConstraintOperator
    value: Any = None
    priority: Priority = "required"

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "operator": self.operator,
            "value": self.value,
            "priority": self.priority,
        }


@dataclass(frozen=True)
class DomainCriterion:
    """Single user preference, hard constraint, or exclusion grounded in the query."""

    rule_id: str
    polarity: Polarity = "positive"
    priority: Priority = "preferred"
    query_quote: str = ""
    target_product_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "rule_id": self.rule_id,
            "polarity": self.polarity,
            "priority": self.priority,
            "query_quote": self.query_quote,
        }
        if self.target_product_type:
            out["target_product_type"] = self.target_product_type
        return out


@dataclass(frozen=True)
class DomainRequest:
    """Generic standalone request object."""

    query: str
    candidates: tuple[CandidateItem, ...]
    top_k: int = 5
    structured_constraints: tuple[StructuredConstraint, ...] = ()


@dataclass(frozen=True)
class DomainPlan:
    """Structured plan produced by LLM planner or deterministic planner."""

    mode: str = "shortlist"
    requested_product_types: tuple[str, ...] = ()
    requested_categories: tuple[str, ...] = ()
    criteria: tuple[DomainCriterion, ...] = ()
    structured_constraints: tuple[StructuredConstraint, ...] = ()
    unsupported_criteria: tuple[str, ...] = ()
    ambiguous_terms: tuple[str, ...] = ()

    @property
    def active_rule_ids(self) -> tuple[str, ...]:
        seen: list[str] = []
        for c in self.criteria:
            if c.rule_id not in seen:
                seen.append(c.rule_id)
        return tuple(seen)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "requested_product_types": list(self.requested_product_types),
            "requested_categories": list(self.requested_categories),
            "criteria": [c.to_dict() for c in self.criteria],
            "structured_constraints": [sc.to_dict() for sc in self.structured_constraints],
            "unsupported_criteria": list(self.unsupported_criteria),
            "ambiguous_terms": list(self.ambiguous_terms),
        }


@dataclass(frozen=True)
class Evidence:
    """Traceable evidence extracted deterministically from item fields."""

    rule_id: str
    status: str
    field: str | None = None
    phrase: str | None = None
    source_snippet: str | None = None
    evidence_type: str = "lexical_catalog_claim"

    @property
    def source_field(self) -> str | None:
        return self.field

    @property
    def matched_phrase(self) -> str | None:
        return self.phrase

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "status": self.status,
            "field": self.field,
            "source_field": self.field,
            "phrase": self.phrase,
            "matched_phrase": self.phrase,
            "source_snippet": self.source_snippet,
            "evidence_type": self.evidence_type,
        }


@dataclass(frozen=True)
class ScoreBreakdown:
    """Explainable decomposition of domain scoring."""

    base_score: float
    product_type_relevance: float
    attribute_match_score: float
    preference_score: float
    conflict_penalty: float
    domain_score: float
    final_score: float

    def to_dict(self) -> dict[str, float]:
        return {
            "base_score": round(self.base_score, 5),
            "product_type_relevance": round(self.product_type_relevance, 5),
            "attribute_match_score": round(self.attribute_match_score, 5),
            "preference_score": round(self.preference_score, 5),
            "conflict_penalty": round(self.conflict_penalty, 5),
            "domain_score": round(self.domain_score, 5),
            "final_score": round(self.final_score, 5),
        }


@dataclass(frozen=True)
class ConstraintEvaluation:
    """Result of hard-constraint, structured-constraint, and exclusion checks on one item."""

    item_id: str
    eligible: bool
    product_type_matched: bool
    rejection_reasons: tuple[str, ...] = ()
    hard_passed: tuple[str, ...] = ()
    hard_failed: tuple[str, ...] = ()
    exclusions_violated: tuple[str, ...] = ()


@dataclass(frozen=True)
class RefinedItem:
    """Candidate enriched with domain evidence, scores, and traceable reason."""

    product_id: str
    base_score: float
    adjusted_score: float
    evidence: tuple[Evidence, ...]
    original: Any
    detected_product_type: str = ""
    score_breakdown: ScoreBreakdown | None = None
    matched_criteria: tuple[str, ...] = ()
    conflicting_criteria: tuple[str, ...] = ()
    unknown_criteria: tuple[str, ...] = ()
    selection_reason: str = ""

    @property
    def item_id(self) -> str:
        return self.product_id

    @property
    def final_score(self) -> float:
        return self.adjusted_score

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "item_id": self.product_id,
            "product_id": self.product_id,
            "base_score": round(self.base_score, 5),
            "domain_score": round(self.adjusted_score, 5),
            "final_score": round(self.adjusted_score, 5),
            "detected_product_type": self.detected_product_type,
            "matched_criteria": list(self.matched_criteria),
            "conflicting_criteria": list(self.conflicting_criteria),
            "unknown_criteria": list(self.unknown_criteria),
            "evidence": [e.to_dict() for e in self.evidence],
            "selection_reason": self.selection_reason,
        }
        if self.score_breakdown is not None:
            out["score_breakdown"] = self.score_breakdown.to_dict()
        return out


@dataclass(frozen=True)
class DomainResult:
    """Generic structured output returned by the Domain-Specific Agent."""

    domain: str
    mode: str
    active_rules: tuple[str, ...]
    items: tuple[RefinedItem, ...]
    groups: tuple[dict[str, Any], ...]
    candidate_count: int
    llm_calls: int
    domain_version: str = "2.0"
    status: str = "success"
    requested_product_types: tuple[str, ...] = ()
    hard_constraints: tuple[dict[str, Any], ...] = ()
    soft_preferences: tuple[dict[str, Any], ...] = ()
    exclusions: tuple[dict[str, Any], ...] = ()
    unsupported_criteria: tuple[str, ...] = ()
    eligible_count: int = 0
    selected_count: int = 0
    transformation: dict[str, Any] = field(default_factory=dict)
    comparison: dict[str, Any] | None = None
    rejection_summary: tuple[dict[str, Any], ...] = ()
    execution_mode: str = "gemini_bounded"
    fallback_used: bool = False
    warnings: tuple[str, ...] = ()

    def ranked_products(self) -> list[Any]:
        """Return selected original objects preserving base scores."""
        return [entry.original for entry in self.items]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "domain": self.domain,
            "domain_version": self.domain_version,
            "status": self.status,
            "mode": self.mode,
            "requested_product_types": list(self.requested_product_types),
            "active_rules": list(self.active_rules),
            "constraints": {
                "hard_constraints": list(self.hard_constraints),
                "soft_preferences": list(self.soft_preferences),
                "exclusions": list(self.exclusions),
            },
            "unsupported_criteria": list(self.unsupported_criteria),
            "candidate_count": self.candidate_count,
            "eligible_count": self.eligible_count,
            "selected_count": self.selected_count or len(self.items),
            "llm_calls": self.llm_calls,
            "execution_mode": self.execution_mode,
            "fallback_used": self.fallback_used,
            "warnings": list(self.warnings),
            "items": [x.to_dict() for x in self.items],
            "groups": list(self.groups),
            "transformation": dict(self.transformation),
            "rejection_summary": list(self.rejection_summary),
        }
        if self.comparison is not None:
            out["comparison"] = self.comparison
        return out


@dataclass(frozen=True)
class _DictItemShim:
    product_id: str
    title: str
    description: str = ""
    category: str = ""
    product_type: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _DictCandidateShim:
    product: _DictItemShim
    similarity: float = 0.0


@dataclass(frozen=True)
class _DictRankedShim:
    candidate: _DictCandidateShim
    score: float


def adapt_candidates(ranked: Iterable[Any]) -> list[CandidateItem]:
    """Normalize dicts, CandidateItems, or group RankedProduct objects via duck typing."""
    records: list[CandidateItem] = []
    seen: set[str] = set()
    for entry in ranked:
        if isinstance(entry, CandidateItem):
            rec = entry
        elif isinstance(entry, dict):
            iid = str(entry.get("item_id") or entry.get("product_id") or entry.get("id") or "").strip()
            if not iid:
                raise ValueError("Candidate dict missing item_id/product_id")
            raw_score = float(entry.get("base_score", entry.get("score", 0.5)))
            attrs = dict(entry.get("attributes") or entry.get("structured_attributes") or {})
            meta = dict(entry.get("metadata") or {})
            for extra_key in ("brand", "ingredients", "features", "price"):
                if extra_key in entry and extra_key not in meta:
                    meta[extra_key] = entry[extra_key]
            shim = _DictItemShim(
                product_id=iid,
                title=str(entry.get("title") or "").strip(),
                description=str(entry.get("description") or "").strip(),
                category=str(entry.get("category") or "").strip(),
                product_type=str(entry.get("product_type") or "").strip(),
                attributes=attrs,
                metadata=meta,
            )
            orig = _DictRankedShim(_DictCandidateShim(shim, raw_score), raw_score)
            rec = CandidateItem(
                item_id=iid,
                title=shim.title,
                description=shim.description,
                category=shim.category,
                product_type=shim.product_type,
                attributes=attrs,
                metadata=meta,
                base_score=raw_score,
                original=orig,
            )
        else:
            candidate = getattr(entry, "candidate", None)
            product = getattr(candidate, "product", None) if candidate is not None else entry
            iid = str(
                getattr(product, "item_id", None) or getattr(product, "product_id", "")
            ).strip()
            if not iid:
                raise ValueError("Candidate object missing item_id/product_id")
            raw_score = float(getattr(entry, "score", getattr(entry, "base_score", 0.5)))
            attrs = dict(
                getattr(product, "attributes", None)
                or getattr(product, "structured_attributes", None)
                or {}
            )
            meta = dict(getattr(product, "metadata", None) or {})
            for extra_key in ("brand", "ingredients", "features", "price"):
                val = getattr(product, extra_key, None)
                if val is not None and val != "" and val != () and extra_key not in meta:
                    meta[extra_key] = val
            rec = CandidateItem(
                item_id=iid,
                title=str(getattr(product, "title", "") or "").strip(),
                description=str(getattr(product, "description", "") or "").strip(),
                category=str(getattr(product, "category", "") or "").strip(),
                product_type=str(getattr(product, "product_type", "") or "").strip(),
                attributes=attrs,
                metadata=meta,
                base_score=raw_score,
                original=entry,
            )

        if rec.item_id in seen:
            raise ValueError(f"Duplicate candidate: {rec.item_id}")
        if not math.isfinite(rec.base_score) or not 0.0 <= rec.base_score <= 1.0:
            raise ValueError("Candidate score must be finite and in [0, 1]")
        seen.add(rec.item_id)
        records.append(rec)
    return records

