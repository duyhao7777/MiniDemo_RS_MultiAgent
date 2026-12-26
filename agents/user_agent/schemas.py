"""Pydantic v2 schemas for the domain-agnostic User Agent module.

Defines the standardized communication contracts between:
- Manager Agent -> User Agent (`UserAgentRequest`)
- User Agent -> Manager Agent (`UserAgentResponse`)
- Feedback Agent -> User Agent (`FeedbackEvent`)
"""

from __future__ import annotations

from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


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
