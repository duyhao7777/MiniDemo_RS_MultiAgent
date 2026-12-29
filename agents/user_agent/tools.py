"""LangChain tools exposed to the Hybrid User Agent Decision Core.

Provides 4 domain-agnostic tools backed by the two-tier UserKnowledgeBase
(SQLite + ChromaDB) and the Content-Based TF-IDF + Time-Decay profiler:
    1. `get_user_profile(user_id)`
    2. `analyze_user_behavior_and_vector(user_id)`
    3. `retrieve_episodic_memory(user_id, query)`
    4. `handle_cold_start_check(user_id)`
"""

from __future__ import annotations

import json
from typing import Any, Optional

from langchain_core.tools import BaseTool, tool

from agents.user_agent.content_based import (
    COLD_START_MIN_INTERACTIONS,
    DEFAULT_DECAY_LAMBDA,
    build_user_content_profile,
)
from agents.user_agent.knowledge_base import UserKnowledgeBase, get_default_kb
from agents.user_agent.privacy import sanitize_profile_for_llm, sanitize_tool_output_for_llm


def _resolve_kb(kb: Optional[UserKnowledgeBase]) -> UserKnowledgeBase:
    return kb if kb is not None else get_default_kb()


def _impl_get_user_profile(user_id: str, kb: Optional[UserKnowledgeBase] = None) -> dict[str, Any]:
    store = _resolve_kb(kb)
    record = store.get_user(user_id)
    if record is None:
        return {
            "found": False,
            "user_id": user_id,
            "demographics": {},
            "preferences": {},
            "constraints": [],
            "message": "No existing user profile found in SQLite.",
        }
    return sanitize_profile_for_llm(
        {
            "found": True,
            "user_id": record["user_id"],
            "demographics": record["demographics"],
            "preferences": record["preferences"],
            "constraints": record["constraints"],
        }
    )


def _impl_analyze_user_behavior_and_vector(
    user_id: str,
    kb: Optional[UserKnowledgeBase] = None,
    decay_lambda: float = DEFAULT_DECAY_LAMBDA,
) -> dict[str, Any]:
    store = _resolve_kb(kb)
    interactions = store.get_interactions(user_id)
    profile = build_user_content_profile(
        interactions,
        decay_lambda=decay_lambda,
        cold_start_threshold=COLD_START_MIN_INTERACTIONS,
    )
    recent_summary = [
        {
            "item_id": item["item_id"],
            "item_name": item["item_name"],
            "item_tags": item["item_tags"],
            "action": item["action"],
            "score": item["score"],
            "review_text": item["review_text"],
            "timestamp": item["timestamp"],
        }
        for item in interactions[:8]
    ]
    payload = profile.to_dict()
    payload["user_id"] = user_id
    payload["recent_interactions"] = recent_summary
    return sanitize_tool_output_for_llm("analyze_user_behavior_and_vector", payload)


def _impl_retrieve_episodic_memory(
    user_id: str,
    query: str,
    kb: Optional[UserKnowledgeBase] = None,
    top_k: int = 5,
    max_distance: Optional[float] = None,
) -> dict[str, Any]:
    store = _resolve_kb(kb)
    results = store.query_episodic_memory(
        user_id=user_id,
        query=query,
        top_k=top_k,
        max_distance=max_distance,
    )
    return sanitize_tool_output_for_llm(
        "retrieve_episodic_memory",
        {
            "user_id": user_id,
            "query": query,
            "count": len(results),
            "notes": [entry["note"] for entry in results],
            "records": results,
        },
    )


def _impl_handle_cold_start_check(
    user_id: str,
    kb: Optional[UserKnowledgeBase] = None,
) -> dict[str, Any]:
    store = _resolve_kb(kb)
    user = store.get_user(user_id)
    interaction_count = store.count_interactions(user_id)
    is_cold_start = interaction_count < COLD_START_MIN_INTERACTIONS

    if is_cold_start:
        strategy = (
            "User is in COLD-START state (< 3 interactions). Rely primarily on the current "
            "query intent, any explicit constraints/demographics in profile, and avoid "
            "fabricating unverified long-term preferences."
        )
    else:
        strategy = (
            "User is a WARM user (>= 3 interactions). Combine content-based TF-IDF + "
            "time-decay profile vector, episodic memory notes, and current query context."
        )

    return {
        "user_id": user_id,
        "user_exists": user is not None,
        "interaction_count": interaction_count,
        "cold_start_threshold": COLD_START_MIN_INTERACTIONS,
        "is_cold_start": is_cold_start,
        "recommended_strategy": strategy,
    }


def create_user_agent_tools(
    kb: Optional[UserKnowledgeBase] = None,
    decay_lambda: float = DEFAULT_DECAY_LAMBDA,
) -> list[BaseTool]:
    """Create the 4 LangChain tools bound to a specific UserKnowledgeBase (or default KB)."""

    @tool("get_user_profile")
    def _get_user_profile(user_id: str) -> str:
        """Retrieve a user's stored demographics, stated preferences, and hard constraints from SQLite."""
        return json.dumps(_impl_get_user_profile(user_id, kb=kb), ensure_ascii=False)

    @tool("analyze_user_behavior_and_vector")
    def _analyze_user_behavior_and_vector(user_id: str) -> str:
        """Analyze a user's interaction history with Weighted TF-IDF + Time-Decay to compute user_vector, top positive/negative tags, and cold-start flag."""
        return json.dumps(
            _impl_analyze_user_behavior_and_vector(user_id, kb=kb, decay_lambda=decay_lambda),
            ensure_ascii=False,
        )

    @tool("retrieve_episodic_memory")
    def _retrieve_episodic_memory(user_id: str, query: str) -> str:
        """Semantically retrieve qualitative feedback notes and episodic memories for a user from ChromaDB based on the current query."""
        return json.dumps(
            _impl_retrieve_episodic_memory(user_id, query=query, kb=kb),
            ensure_ascii=False,
        )

    @tool("handle_cold_start_check")
    def _handle_cold_start_check(user_id: str) -> str:
        """Check whether a user is in cold-start state (< 3 interactions) and return the appropriate modeling strategy."""
        return json.dumps(_impl_handle_cold_start_check(user_id, kb=kb), ensure_ascii=False)

    return [
        _get_user_profile,
        _analyze_user_behavior_and_vector,
        _retrieve_episodic_memory,
        _handle_cold_start_check,
    ]


# ----------------------------------------------------------------------
# Module-level default tools (dynamically resolve `get_default_kb()`)
# ----------------------------------------------------------------------


@tool
def get_user_profile(user_id: str) -> str:
    """Retrieve a user's stored demographics, stated preferences, and hard constraints from SQLite."""
    return json.dumps(_impl_get_user_profile(user_id), ensure_ascii=False)


@tool
def analyze_user_behavior_and_vector(user_id: str) -> str:
    """Analyze a user's interaction history with Weighted TF-IDF + Time-Decay to compute user_vector, top positive/negative tags, and cold-start flag."""
    return json.dumps(_impl_analyze_user_behavior_and_vector(user_id), ensure_ascii=False)


@tool
def retrieve_episodic_memory(user_id: str, query: str) -> str:
    """Semantically retrieve qualitative feedback notes and episodic memories for a user from ChromaDB based on the current query."""
    return json.dumps(_impl_retrieve_episodic_memory(user_id, query=query), ensure_ascii=False)


@tool
def handle_cold_start_check(user_id: str) -> str:
    """Check whether a user is in cold-start state (< 3 interactions) and return the appropriate modeling strategy."""
    return json.dumps(_impl_handle_cold_start_check(user_id), ensure_ascii=False)


USER_AGENT_TOOLS: list[BaseTool] = [
    get_user_profile,
    analyze_user_behavior_and_vector,
    retrieve_episodic_memory,
    handle_cold_start_check,
]
