"""Unit tests for Đợt 2: Episodic Memory Filtering, Feedback Idempotency,
Keyword Hygiene & Content-Based tag_boost, plus extra demographic privacy filtering.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage

from agents.user_agent import (
    FeedbackEvent,
    LocalHashingEmbeddingFunction,
    UserAgentRequest,
    UserKnowledgeBase,
    build_user_content_profile,
    run_user_agent,
)
from agents.user_agent.constraints import _dedupe_normalized_keywords
from agents.user_agent.privacy import sanitize_profile_for_llm
from data.mock_user_data import seed_domain_data
from tests.test_user_agent import FakeDecisionLLM


@pytest.fixture()
def temp_kb(tmp_path: Path) -> UserKnowledgeBase:
    return UserKnowledgeBase(
        db_path=tmp_path / "phase2_kb.db",
        chroma_path=None,
        collection_name=f"phase2_{tmp_path.name}",
        embedding_function=LocalHashingEmbeddingFunction(),
        use_ephemeral_chroma=True,
    )


# ----------------------------------------------------------------------
# 1. Episodic Memory Relevance Filtering (ChromaDB)
# ----------------------------------------------------------------------


def test_episodic_memory_filters_unrelated_queries_and_keeps_relevant(
    temp_kb: UserKnowledgeBase,
) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)

    # Same-topic query retrieves relevant note(s) with distance attached
    related = temp_kb.query_episodic_memory(
        "ecom_warm_1",
        "matte black desk accessories",
        top_k=5,
    )
    assert len(related) >= 1
    assert any("matte black" in item["note"].lower() for item in related)
    assert all(isinstance(item["distance"], float) for item in related)

    # Travel/keyboard query still hits relevant note
    keyboard_notes = temp_kb.query_episodic_memory(
        "ecom_warm_1",
        "I need a portable travel keyboard under $180 for working in cafes.",
        top_k=5,
    )
    assert len(keyboard_notes) >= 1

    # Explicit max_distance strictly excludes distant notes
    tight = temp_kb.query_episodic_memory(
        "ecom_warm_1",
        "matte black desk accessories",
        top_k=5,
        max_distance=1.2,
    )
    assert len(tight) == 1
    assert "matte black" in tight[0]["note"].lower()
    assert tight[0]["distance"] <= 1.2

    # Unrelated cross-domain/cross-language query returns empty list
    unrelated = temp_kb.query_episodic_memory(
        "ecom_warm_1",
        "tim cho toi 1 dien thoai duoi 2 trieu",
        top_k=5,
    )
    assert unrelated == []


# ----------------------------------------------------------------------
# 2. Feedback Idempotency (event_id + retry window deduplication)
# ----------------------------------------------------------------------


def test_record_feedback_idempotency_by_event_id_and_retry_window(
    temp_kb: UserKnowledgeBase,
) -> None:
    temp_kb.upsert_user(user_id="u_idem")

    # A. Explicit event_id deduplication
    ev_with_id = FeedbackEvent(
        event_id="evt-001",
        user_id="u_idem",
        item_id="item_1",
        item_name="Silent Wireless Mouse",
        item_tags=["wireless", "silent"],
        score=5.0,
        feedback_text="Very quiet clicks.",
    )
    r1 = temp_kb.record_feedback(ev_with_id, timestamp="2026-12-29T10:00:00+00:00")
    r2 = temp_kb.record_feedback(ev_with_id, timestamp="2026-12-29T12:00:00+00:00")
    assert r1["status"] == "recorded" and r1["deduplicated"] is False
    assert r2["status"] == "deduplicated" and r2["deduplicated"] is True
    assert temp_kb.count_interactions("u_idem") == 1
    assert len(temp_kb.query_episodic_memory("u_idem", "", top_k=10)) == 1

    # B. Retry without event_id (identical user_id, item_id, score, feedback_text within short window)
    ev_retry = FeedbackEvent(
        user_id="u_idem",
        item_id="item_2",
        item_name="Compact Mechanical Keyboard",
        item_tags=["keyboard", "wireless"],
        score=4.5,
        feedback_text="Great tactile feel.",
    )
    r3 = temp_kb.record_feedback(ev_retry, timestamp="2026-12-29T10:05:00+00:00")
    r4 = temp_kb.record_feedback(ev_retry, timestamp="2026-12-29T10:06:00+00:00")
    assert r3["deduplicated"] is False
    assert r4["deduplicated"] is True
    # Still only 2 interactions -> user must still be cold-start (< 3)
    assert temp_kb.count_interactions("u_idem") == 2
    assert len(temp_kb.query_episodic_memory("u_idem", "", top_k=10)) == 2

    # C. Different score or feedback_text IS recorded normally
    ev_changed = FeedbackEvent(
        user_id="u_idem",
        item_id="item_2",
        item_name="Compact Mechanical Keyboard",
        item_tags=["keyboard", "wireless"],
        score=3.5,
        feedback_text="Updated after one month: battery is average.",
    )
    r5 = temp_kb.record_feedback(ev_changed, timestamp="2026-12-29T10:07:00+00:00")
    assert r5["status"] == "recorded" and r5["deduplicated"] is False
    assert temp_kb.count_interactions("u_idem") == 3
    assert len(temp_kb.query_episodic_memory("u_idem", "", top_k=10)) == 3


# ----------------------------------------------------------------------
# 3. top_keywords hygiene on category switch + accent-insensitive dedup
# ----------------------------------------------------------------------


def test_top_keywords_omits_history_on_category_switch_and_dedupes_vietnamese(
    temp_kb: UserKnowledgeBase,
) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)

    # Direct helper check
    deduped = _dedupe_normalized_keywords(
        ["tối giản", "toi gian", "  Tối   Giản ", "pin trâu", "pin trau", "smartphone"]
    )
    assert deduped == ["tối giản", "pin trâu", "smartphone"]

    # End-to-end check: LLM leaks historical keyboard keywords + accented/unaccented dupes
    class _LeakyKeywordsLLM(FakeDecisionLLM):
        def invoke(self, messages: list[BaseMessage]) -> AIMessage:
            msg = super().invoke(messages)
            if getattr(msg, "tool_calls", None):
                return msg
            payload = {
                "profile_summary": "User wants a budget smartphone under 2,000,000 VND.",
                "long_term_preferences": ["wireless", "minimalist"],
                "short_term_preferences": ["điện thoại", "dien thoai", "pin trâu", "pin trau"],
                "negative_preferences": [],
                "hard_constraints": ["price < 2000000 VND"],
                "top_keywords": ["điện thoại", "dien thoai", "wireless", "usb-c", "minimalist", "pin trâu"],
                "reasoning_summary": "Category switched to smartphone.",
            }
            return AIMessage(content=json.dumps(payload, ensure_ascii=False))

    req = UserAgentRequest(
        request_id="req-kw-switch",
        user_id="ecom_warm_1",
        query="tìm cho tôi 1 điện thoại dưới 2 triệu, ưu tiên pin trâu",
        use_history=True,
    )
    resp = run_user_agent(req, kb=temp_kb, llm=_LeakyKeywordsLLM())

    kw_lower = [k.lower() for k in resp.top_keywords]
    # Historical peripheral keywords must NOT leak into smartphone top_keywords
    for stale_kw in ("wireless", "minimalist", "usb-c", "ergonomic", "audio", "noise-cancelling"):
        assert stale_kw not in kw_lower
    # Accented & unaccented duplicates collapsed into one
    assert kw_lower.count("điện thoại") == 1
    assert "dien thoai" not in kw_lower
    assert kw_lower.count("pin trâu") == 1
    assert "pin trau" not in kw_lower


# ----------------------------------------------------------------------
# 4. ContentBasedProfiler tag_boost reduces brand-name dominance
# ----------------------------------------------------------------------


def test_content_based_tag_boost_prioritizes_tags_over_brand_names() -> None:
    ref = datetime(2026, 6, 1, tzinfo=timezone.utc)
    interactions = [
        {
            "item_id": "1",
            "item_name": "QuietPro X999 UltraBrand Headphones",
            "item_tags": ["wireless", "minimalist"],
            "score": 5.0,
            "timestamp": (ref - timedelta(days=1)).isoformat(),
        },
        {
            "item_id": "2",
            "item_name": "ErgoSlim Z123 MegaCorp Mouse",
            "item_tags": ["wireless", "ergonomic"],
            "score": 4.8,
            "timestamp": (ref - timedelta(days=2)).isoformat(),
        },
    ]

    baseline = build_user_content_profile(interactions, reference_time=ref, tag_boost=1)
    boosted = build_user_content_profile(interactions, reference_time=ref, tag_boost=3)

    base_ratio = baseline.user_vector["minimalist"] / baseline.user_vector["quietpro"]
    boost_ratio = boosted.user_vector["minimalist"] / boosted.user_vector["quietpro"]
    assert boost_ratio > base_ratio * 2.0
    assert boosted.user_vector["wireless"] > baseline.user_vector["wireless"]


# ----------------------------------------------------------------------
# 5. Extra non-essential demographic stripping in sanitize_profile_for_llm
# ----------------------------------------------------------------------


def test_sanitize_profile_drops_non_essential_demographics() -> None:
    profile = {
        "user_id": "u1",
        "demographics": {
            "age_group": "25-34",
            "region": "HCM",
            "occupation": "software_engineer",
            "job": "developer",
            "location": "District 1",
            "city": "Ho Chi Minh",
            "age": 28,
            "gender": "male",
        },
        "preferences": {"liked": ["minimalist"]},
        "constraints": ["no wired peripherals"],
    }
    cleaned = sanitize_profile_for_llm(profile)
    for dropped in ("occupation", "job", "location", "city", "age", "gender"):
        assert dropped not in cleaned["demographics"]
    assert cleaned["demographics"]["age_group"] == "25-34"
    assert cleaned["demographics"]["region"] == "HCM"
    # Original dict untouched
    assert profile["demographics"]["occupation"] == "software_engineer"
