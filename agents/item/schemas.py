"""Pydantic schemas for structured output, tool observations, and run results."""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from math import isfinite
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

VerifyFn = Callable[[], tuple[bool, str]]


class TerminationReason(str, Enum):
    COMPLETED = "completed"
    MAX_STEPS = "max_steps"
    BUDGET_EXHAUSTED = "budget_exhausted"
    LOOP_DETECTED = "loop_detected"
    STUCK = "stuck"
    NEEDS_HUMAN = "needs_human"
    ERROR = "error"


class FinalAnswer(BaseModel):
    """Final structured answer validated by Pydantic."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(description="Short final answer for the user: what was done and the result.")
    evidence: list[str] = Field(
        description="Concrete evidence from tool results (product data, computed vector summary, file written)."
    )
    files_written: list[str] = Field(
        description="Relative paths of files the agent wrote in the workspace; empty if none."
    )


class ToolObservation(BaseModel):
    """Normalized JSON observation returned to the model after each tool call."""

    ok: bool
    tool: str
    result: Any = None
    error: str | None = None


class ItemVector(BaseModel):
    """Sparse L2-normalized TF-IDF vector in the shared item vector space."""

    model_config = ConfigDict(extra="forbid")

    product_id: str
    vector_space_id: str
    dim: int = Field(ge=1, description="Total vocabulary dimension of the vector space.")
    vector: dict[str, float] = Field(
        description="Non-zero weights keyed by vocabulary term (sparse representation)."
    )
    normalized: bool = Field(default=True, description="True when the vector has L2 norm 1.")

    @field_validator("vector")
    @classmethod
    def _validate_weights(cls, vector: dict[str, float]) -> dict[str, float]:
        if any(not isfinite(value) or value <= 0 for value in vector.values()):
            raise ValueError("vector weights must be finite positive numbers")
        return vector


class SimilarItem(BaseModel):
    """One item returned by content-based cosine similarity (item seed or text query)."""

    model_config = ConfigDict(extra="forbid")

    product_id: str
    title: str
    category: str
    sub_category: str
    brand: str
    price_vnd: int = Field(ge=0)
    rating: float = Field(ge=0, le=5)
    similarity: float = Field(
        ge=0, le=1, description="Cosine similarity with the seed item (0..1 for TF-IDF)."
    )


class SimilarItems(BaseModel):
    """Deterministic similar-items payload written to similar/<seed>.json."""

    model_config = ConfigDict(extra="forbid")

    seed_product_id: str
    vector_space_id: str
    dim: int = Field(ge=1)
    k: int = Field(ge=1)
    category_filter: str | None = None
    items: list[SimilarItem]


class QueryMatches(BaseModel):
    """Deterministic natural-language/text query payload written to search/<hash>.json."""

    model_config = ConfigDict(extra="forbid")

    query: str
    vector_space_id: str
    dim: int = Field(ge=1)
    k: int = Field(ge=1)
    category_filter: str | None = None
    items: list[SimilarItem]


class AgentResult(BaseModel):
    """Result of one harness run: stop reason, final answer, and runtime metrics."""

    reason: TerminationReason
    detail: str = ""
    answer: FinalAnswer | None = None
    steps: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_s: float = 0.0
    trace_path: str = ""
    run_id: str = ""

    @property
    def completed(self) -> bool:
        return self.reason is TerminationReason.COMPLETED


class ItemAgentResult(BaseModel):
    """Agent run plus the deterministic item vector read back from the workspace."""

    run: AgentResult
    item: ItemVector | None = None

    @property
    def completed(self) -> bool:
        return self.run.completed and self.item is not None


class ItemSimilarResult(BaseModel):
    """Agent run plus the verified similar-items list read back from the workspace."""

    run: AgentResult
    similar: SimilarItems | None = None

    @property
    def completed(self) -> bool:
        return self.run.completed and self.similar is not None


class ItemQueryResult(BaseModel):
    """Agent run plus the verified text-query matches read back from the workspace."""

    run: AgentResult
    matches: QueryMatches | None = None

    @property
    def completed(self) -> bool:
        return self.run.completed and self.matches is not None
