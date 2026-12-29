"""Pydantic v2 schemas for the domain-agnostic User Agent module.

Defines the standardized communication contracts between:
- Manager Agent -> User Agent (`UserAgentRequest`)
- User Agent -> Manager Agent (`UserAgentResponse`)
- Feedback Agent -> User Agent (`FeedbackEvent`)
"""

from __future__ import annotations

from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agents.user_agent.policy import TerminationReason


class UserAgentRequest(BaseModel):
    """Request payload sent from the Manager Agent to the User Agent."""

    model_config = ConfigDict(extra="ignore")

    request_id: str = Field(
        default_factory=lambda: f"req-{uuid4().hex[:12]}",
        description="Unique correlation ID for tracing across agents.",
    )
    user_id: str = Field(..., min_length=1, description="Unique identifier of the target user.")
    session_id: str = Field(
        default="default_session",
        description="Current conversation or browsing session identifier.",
    )
    query: str = Field(
        ...,
        description="Current user utterance or recommendation intent forwarded by Manager Agent.",
    )
    use_history: bool = Field(
        default=True,
        description="Whether to incorporate historical interactions and episodic memory.",
    )


class UserAgentResponse(BaseModel):
    """Structured user representation returned by the User Agent to the Manager Agent."""

    model_config = ConfigDict(extra="ignore")

    request_id: str = Field(..., description="Correlation ID matching the incoming UserAgentRequest.")
    user_id: str = Field(..., description="Target user identifier.")
    is_cold_start: bool = Field(
        ...,
        description="True when the user has fewer than 3 historical interactions.",
    )
    profile_summary: str = Field(
        ...,
        description="Concise natural-language summary of the user's profile and current intent.",
    )
    long_term_preferences: list[str] = Field(
        default_factory=list,
        description="Stable positive preferences derived from user profile and interaction history.",
    )
    short_term_preferences: list[str] = Field(
        default_factory=list,
        description="Immediate, context-dependent preferences extracted from the current query.",
    )
    negative_preferences: list[str] = Field(
        default_factory=list,
        description="Disliked attributes, tags, or topics to avoid or down-rank.",
    )
    hard_constraints: list[str] = Field(
        default_factory=list,
        description="Strict filters/requirements combining stored constraints and query constraints.",
    )
    user_vector: dict[str, float] = Field(
        default_factory=dict,
        description="Time-decayed weighted TF-IDF user profile vector (term -> weight).",
    )
    vector_space_id: Optional[str] = Field(
        default=None,
        description=(
            "Optional identifier of the shared TF-IDF vector space artifact when projected "
            "via SharedTfidfVectorAdapter; None when using the standalone local TF-IDF space."
        ),
    )
    top_keywords: list[str] = Field(
        default_factory=list,
        description="Highest-priority descriptive keywords for downstream retrieval/ranking.",
    )
    episodic_notes: list[str] = Field(
        default_factory=list,
        description="Relevant episodic feedback notes retrieved semantically from ChromaDB.",
    )
    reasoning_trace: list[str] = Field(
        default_factory=list,
        description="Step-by-step audit trail of tool invocations and profiling decisions.",
    )
    termination_reason: str = Field(
        default=TerminationReason.COMPLETED.value,
        description=(
            "Execution termination status ('completed', 'fallback_offline', 'max_steps', "
            "'budget_exhausted', 'loop_detected', or 'error')."
        ),
    )
    token_usage: dict[str, int] = Field(
        default_factory=dict,
        description="Accumulated LLM token usage metrics (input_tokens, output_tokens, total_tokens).",
    )
    trace_path: Optional[str] = Field(
        default=None,
        description="Optional path to the redacted JSONL trace file when tracing is enabled.",
    )

    @property
    def completed(self) -> bool:
        """Return True when the run produced a usable profile without hitting a hard stop.

        Includes both normal completion (`TerminationReason.COMPLETED`) and degraded
        offline completion (`TerminationReason.FALLBACK_OFFLINE`); callers that need
        strictly live-LLM runs can inspect `termination_reason` directly.
        """
        return self.termination_reason in {
            TerminationReason.COMPLETED.value,
            TerminationReason.FALLBACK_OFFLINE.value,
        }


class FeedbackEvent(BaseModel):
    """Dynamic feedback payload sent from the Feedback Agent to update the User Knowledge Base."""

    model_config = ConfigDict(extra="ignore")

    user_id: str = Field(..., min_length=1, description="Target user identifier.")
    item_id: str = Field(..., min_length=1, description="Unique identifier of the evaluated item.")
    item_name: str = Field(..., min_length=1, description="Human-readable name/title of the item.")
    item_tags: list[str] = Field(
        default_factory=list,
        description="Domain-agnostic descriptive tags/attributes of the item.",
    )
    score: float = Field(
        ...,
        ge=1.0,
        le=5.0,
        description="Numeric rating/feedback score on a 1.0 to 5.0 scale (3.0 is neutral).",
    )
    feedback_text: str = Field(
        default="",
        description="Free-text explanation, review, or behavioral note from the user/Feedback Agent.",
    )
    new_constraint: Optional[str] = Field(
        default=None,
        description="Optional new hard constraint discovered from this feedback event.",
    )
    event_id: Optional[str] = Field(
        default=None,
        description="Optional idempotency key for deduplicating retried feedback events.",
    )



def _validate_clean_str_list(value: Any, field_name: str) -> list[str]:
    """Strictly validate that `value` is a list of strings, trimming and deduplicating."""
    if not isinstance(value, list):
        raise ValueError(f"Field '{field_name}' must be a list of strings, got {type(value).__name__}.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            raise ValueError(
                f"Element {idx} of '{field_name}' must be a string, got {type(item).__name__}."
            )
        text = item.strip()
        if not text:
            continue
        key = text.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(text)
    return cleaned


class LLMSynthesisOutput(BaseModel):
    """Internal Pydantic v2 schema validating structured JSON output from the Decision Core LLM.

    Kept internal so public schemas (`UserAgentRequest`, `UserAgentResponse`, `FeedbackEvent`)
    remain 100% backward compatible with downstream agents.
    """

    model_config = ConfigDict(extra="ignore")

    profile_summary: str = Field(
        ...,
        description="Required non-empty concise summary of the user's profile and current intent.",
    )
    long_term_preferences: list[str] = Field(
        default_factory=list,
        description="Stable long-term preferences backed by historical profile/interactions.",
    )
    short_term_preferences: list[str] = Field(
        default_factory=list,
        description="Immediate, flexible soft preferences for the current session query.",
    )
    negative_preferences: list[str] = Field(
        default_factory=list,
        description="Disliked attributes or soft avoidance preferences.",
    )
    hard_constraints: list[str] = Field(
        default_factory=list,
        description="Strict Pass/Fail constraints applicable to the current query context only.",
    )
    top_keywords: list[str] = Field(
        default_factory=list,
        description="Highest-priority descriptive keywords for retrieval.",
    )
    retained_stored_constraints: list[str] = Field(
        default_factory=list,
        description="Subset of historical stored constraints verified as still relevant and non-conflicting.",
    )
    dropped_stored_constraints: list[str] = Field(
        default_factory=list,
        description="Subset of historical stored constraints dropped due to conflict or category mismatch.",
    )
    reasoning_summary: str = Field(
        default="",
        description="Brief high-level explanation of constraint and preference decisions.",
    )

    @field_validator("profile_summary", mode="before")
    @classmethod
    def _validate_profile_summary(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(f"Field 'profile_summary' must be a string, got {type(value).__name__}.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field 'profile_summary' must not be empty.")
        return cleaned

    @field_validator("reasoning_summary", mode="before")
    @classmethod
    def _validate_reasoning_summary(cls, value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError(
                f"Field 'reasoning_summary' must be a string, got {type(value).__name__}."
            )
        return value.strip()

    @field_validator(
        "long_term_preferences",
        "short_term_preferences",
        "negative_preferences",
        "hard_constraints",
        "top_keywords",
        "retained_stored_constraints",
        "dropped_stored_constraints",
        mode="before",
    )
    @classmethod
    def _validate_string_lists(cls, value: Any, info: Any) -> list[str]:
        if value is None:
            return []
        return _validate_clean_str_list(value, info.field_name)
