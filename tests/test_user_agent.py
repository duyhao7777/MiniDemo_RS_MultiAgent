"""Unit tests for the domain-agnostic Hybrid User Agent module.

Runs 100% offline with zero API keys required (uses a deterministic mock LLM
and LocalHashingEmbeddingFunction for ChromaDB).
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from sklearn.feature_extraction.text import TfidfVectorizer

from agents.user_agent import (
    FeedbackEvent,
    LocalHashingEmbeddingFunction,
    ResilientLLMRouter,
    UserAgentRequest,
    UserAgentResponse,
    UserKnowledgeBase,
    build_user_content_profile,
    compute_time_decay_weight,
    create_user_agent_tools,
    resolve_candidate_models,
    run_user_agent,
    update_user_feedback,
)
from agents.user_agent.agent import (
    _extract_query_signals,
    _filter_stored_constraints_for_context,
    _tokenize_content_words,
)
from agents.user_agent.schemas import LLMSynthesisOutput
from data.mock_user_data import seed_domain_data


class FakeDecisionLLM:
    """Deterministic tool-calling mock LLM compatible with LangGraph's bind_tools/invoke.

    Simulates a realistic ReAct Decision Core:
    1. First turn: calls `handle_cold_start_check(user_id)`.
    2. Second turn: if `use_history=True`, calls `get_user_profile`, plus
       `analyze_user_behavior_and_vector` and `retrieve_episodic_memory` when not cold-start.
    3. Final turn: synthesizes structured JSON extracting short-term preferences
       and query constraints directly from the prompt's `query`.
    """

    def __init__(self) -> None:
        self._bound_tools: list[Any] = []

    def bind_tools(self, tools: list[Any]) -> "FakeDecisionLLM":
        self._bound_tools = list(tools)
        return self

    @staticmethod
    def _parse_request_fields(messages: list[BaseMessage]) -> tuple[str, str, bool]:
        user_id = ""
        query = ""
        use_history = True
        for msg in messages:
            if isinstance(msg, HumanMessage):
                text = str(msg.content)
                m_uid = re.search(r"- user_id:\s*(.+)", text)
                m_q = re.search(r"- query:\s*(.+)", text)
                m_hist = re.search(r"- use_history:\s*(True|False)", text)
                if m_uid:
                    user_id = m_uid.group(1).strip()
                if m_q:
                    query = m_q.group(1).strip()
                if m_hist:
                    use_history = m_hist.group(1) == "True"
        return user_id, query, use_history

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        user_id, query, use_history = self._parse_request_fields(messages)

        tool_results: dict[str, dict[str, Any]] = {}
        for msg in messages:
            if isinstance(msg, ToolMessage) and msg.name:
                try:
                    tool_results[msg.name] = json.loads(str(msg.content))
                except json.JSONDecodeError:
                    tool_results[msg.name] = {}

        # Step 1: Always check cold start first
        if "handle_cold_start_check" not in tool_results:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_cold_1",
                        "name": "handle_cold_start_check",
                        "args": {"user_id": user_id},
                    }
                ],
            )

        is_cold_start = bool(tool_results["handle_cold_start_check"].get("is_cold_start", True))

        # Step 2: Gather profile / behavior / episodic memory when use_history is True
        if use_history and "get_user_profile" not in tool_results:
            calls = [
                {
                    "id": "call_prof_2",
                    "name": "get_user_profile",
                    "args": {"user_id": user_id},
                }
            ]
            if not is_cold_start:
                calls.append(
                    {
                        "id": "call_vec_3",
                        "name": "analyze_user_behavior_and_vector",
                        "args": {"user_id": user_id},
                    }
                )
                calls.append(
                    {
                        "id": "call_epi_4",
                        "name": "retrieve_episodic_memory",
                        "args": {"user_id": user_id, "query": query},
                    }
                )
            return AIMessage(content="", tool_calls=calls)

        # Step 3: Final structured JSON synthesis (Phase 1 context-aware mock)
        behavior = tool_results.get("analyze_user_behavior_and_vector", {})
        profile = tool_results.get("get_user_profile", {})
        pos_tags = behavior.get("top_positive_tags", [])
        neg_tags = behavior.get("top_negative_tags", [])
        stored_constraints = profile.get("constraints", []) if use_history else []
        recent_items = behavior.get("recent_interactions", [])

        query_hard, query_soft_pos, query_soft_neg = _extract_query_signals(query)
        retained_stored: list[str] = []
        dropped_stored: list[str] = []
        if use_history and stored_constraints:
            retained_stored, dropped_stored = _filter_stored_constraints_for_context(
                stored_constraints=stored_constraints,
                query=query,
                query_hard_constraints=query_hard,
                behavior_tags=pos_tags,
                recent_items=recent_items,
            )

        query_terms = list(_tokenize_content_words(query))[:5]
        short_term = list(dict.fromkeys([*query_soft_pos, *query_terms]))

        payload = {
            "profile_summary": (
                f"{'Cold-start' if is_cold_start else 'Warm'} user {user_id} seeking: {query}"
            ),
            "long_term_preferences": pos_tags[:5] if (use_history and not is_cold_start) else [],
            "short_term_preferences": short_term,
            "negative_preferences": list(
                dict.fromkeys(
                    [*query_soft_neg, *(neg_tags[:5] if (use_history and not is_cold_start) else [])]
                )
            ),
            "hard_constraints": list(dict.fromkeys([*query_hard, *retained_stored])),
            "retained_stored_constraints": retained_stored,
            "dropped_stored_constraints": dropped_stored,
            "top_keywords": (pos_tags[:4] if use_history else []) + query_terms[:4],
            "reasoning_summary": (
                f"Synthesized user representation (cold_start={is_cold_start}, use_history={use_history})."
            ),
        }
        return AIMessage(content=json.dumps(payload, ensure_ascii=False))


@pytest.fixture()
def temp_kb(tmp_path: Path) -> UserKnowledgeBase:
    """Isolated two-tier UserKnowledgeBase per test (SQLite + Ephemeral ChromaDB)."""
    return UserKnowledgeBase(
        db_path=tmp_path / "test_user_kb.db",
        chroma_path=None,
        collection_name=f"test_episodic_{tmp_path.name}",
        embedding_function=LocalHashingEmbeddingFunction(),
        use_ephemeral_chroma=True,
    )


# ----------------------------------------------------------------------
# 1. Knowledge Base Tests (SQLite + ChromaDB + Feedback Sync)
# ----------------------------------------------------------------------


def test_sqlite_and_chromadb_storage_and_user_isolation(temp_kb: UserKnowledgeBase) -> None:
    temp_kb.upsert_user(
        user_id="u_alpha",
        demographics={"age_group": "25-34"},
        preferences={"liked": ["minimalist", "quiet"]},
        constraints=["budget <= $200"],
    )
    user = temp_kb.get_user("u_alpha")
    assert user is not None
    assert user["demographics"]["age_group"] == "25-34"
    assert user["constraints"] == ["budget <= $200"]

    temp_kb.add_interaction(
        user_id="u_alpha",
        item_id="i1",
        item_name="Quiet Wireless Keyboard",
        item_tags=["wireless", "quiet"],
        action="purchase",
        score=5.0,
        review_text="Great feel",
    )
    interactions = temp_kb.get_interactions("u_alpha")
    assert len(interactions) == 1
    assert interactions[0]["item_tags"] == ["wireless", "quiet"]

    # ChromaDB episodic memory isolation between users
    temp_kb.add_episodic_note("u_alpha", "Prefers quiet matte black office peripherals.")
    temp_kb.add_episodic_note("u_beta", "Loves loud neon racing arcade games.")

    alpha_notes = temp_kb.query_episodic_memory("u_alpha", "office keyboard matte black", top_k=5)
    assert len(alpha_notes) == 1
    assert "matte black" in alpha_notes[0]["note"]
    assert alpha_notes[0]["metadata"]["user_id"] == "u_alpha"

    # Querying a user with no episodic notes returns empty list safely
    assert temp_kb.query_episodic_memory("u_nonexistent", "anything") == []


def test_record_feedback_updates_both_sqlite_and_chromadb(temp_kb: UserKnowledgeBase) -> None:
    temp_kb.upsert_user(user_id="u_fb", constraints=["no plastic"])
    event = FeedbackEvent(
        user_id="u_fb",
        item_id="item_99",
        item_name="Silent Matte Travel Mouse",
        item_tags=["wireless", "silent", "travel"],
        score=4.8,
        feedback_text="Compact and fits cleanly in my laptop sleeve.",
        new_constraint="weight <= 100g",
    )

    result = temp_kb.record_feedback(event)
    assert result["status"] == "recorded"
    assert result["constraint_added"] is True

    # SQLite interaction + constraint check
    user = temp_kb.get_user("u_fb")
    assert user is not None
    assert "no plastic" in user["constraints"]
    assert "weight <= 100g" in user["constraints"]

    interactions = temp_kb.get_interactions("u_fb")
    assert len(interactions) == 1
    assert interactions[0]["item_id"] == "item_99"
    assert interactions[0]["action"] == "feedback"
    assert interactions[0]["score"] == 4.8

    # ChromaDB episodic note check
    notes = temp_kb.query_episodic_memory("u_fb", "compact mouse laptop sleeve", top_k=3)
    assert len(notes) == 1
    assert "Silent Matte Travel Mouse" in notes[0]["note"]
    assert "weight <= 100g" in notes[0]["note"]

    # Recording duplicate constraint does not duplicate entry in SQLite
    dup_result = temp_kb.record_feedback(event)
    assert dup_result["constraint_added"] is False
    assert len(temp_kb.get_user("u_fb")["constraints"]) == 2


# ----------------------------------------------------------------------
# 2. Content-Based Weighted TF-IDF + Time-Decay Algorithm Tests
# ----------------------------------------------------------------------


def test_content_based_weighted_tfidf_and_time_decay_exact_math() -> None:
    ref_time = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    decay_lambda = 0.05

    interactions = [
        {
            "item_id": "1",
            "item_name": "Alpha",
            "item_tags": ["wireless", "minimalist"],
            "score": 5.0,  # positive recent
            "timestamp": (ref_time - timedelta(days=1)).isoformat(),
        },
        {
            "item_id": "2",
            "item_name": "Beta",
            "item_tags": ["vintage", "heavy"],
            "score": 5.0,  # positive but old -> heavily decayed
            "timestamp": (ref_time - timedelta(days=90)).isoformat(),
        },
        {
            "item_id": "3",
            "item_name": "Gamma",
            "item_tags": ["wired", "plastic"],
            "score": 1.0,  # negative recent
            "timestamp": (ref_time - timedelta(days=2)).isoformat(),
        },
    ]

    profile = build_user_content_profile(
        interactions,
        decay_lambda=decay_lambda,
        reference_time=ref_time,
    )

    assert profile.is_cold_start is False
    assert profile.interaction_count == 3

    # Independently compute exact expected vector
    w0 = (5.0 - 3.0) * math.exp(-decay_lambda * 1.0)
    w1 = (5.0 - 3.0) * math.exp(-decay_lambda * 90.0)
    w2 = (1.0 - 3.0) * math.exp(-decay_lambda * 2.0)
    assert math.isclose(compute_time_decay_weight(5.0, 1.0, decay_lambda), w0, rel_tol=1e-9)
    assert w0 > w1 > 0.0
    assert w2 < 0.0

    docs = ["Alpha wireless minimalist", "Beta vintage heavy", "Gamma wired plastic"]
    vec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w[\w-]*\b", stop_words="english")
    mat = vec.fit_transform(docs).toarray()
    weights = np.array([w0, w1, w2])
    expected_vec = (weights @ mat) / np.sum(np.abs(weights))
    expected_map = {
        term: round(float(val), 4)
        for term, val in zip(vec.get_feature_names_out(), expected_vec)
    }

    for term, expected_val in expected_map.items():
        assert profile.user_vector[term] == pytest.approx(expected_val, abs=1e-4)

    # Recent positive tag strictly outweighs old positive tag
    assert profile.user_vector["wireless"] > profile.user_vector["vintage"] > 0.0
    # Negative interaction produces negative weights & negative tags
    assert profile.user_vector["wired"] < 0.0
    assert "wireless" in profile.top_positive_tags
    assert "wired" in profile.top_negative_tags
    assert "plastic" in profile.top_negative_tags


def test_cold_start_detection_and_edge_cases() -> None:
    ref_time = datetime(2026, 6, 1, tzinfo=timezone.utc)

    # 0 interactions -> cold start
    empty_profile = build_user_content_profile([], reference_time=ref_time)
    assert empty_profile.is_cold_start is True
    assert empty_profile.user_vector == {}

    # 2 interactions -> still cold start (< 3)
    two_interactions = [
        {"item_id": "1", "item_name": "Item A", "item_tags": ["sci-fi"], "score": 5.0, "timestamp": ref_time.isoformat()},
        {"item_id": "2", "item_name": "Item B", "item_tags": ["thriller"], "score": 4.5, "timestamp": ref_time.isoformat()},
    ]
    two_profile = build_user_content_profile(two_interactions, reference_time=ref_time)
    assert two_profile.is_cold_start is True
    assert two_profile.interaction_count == 2
    assert "sci-fi" in two_profile.top_positive_tags

    # 3 interactions -> warm user
    three_interactions = two_interactions + [
        {"item_id": "3", "item_name": "Item C", "item_tags": ["mystery"], "score": 4.0, "timestamp": ref_time.isoformat()}
    ]
    three_profile = build_user_content_profile(three_interactions, reference_time=ref_time)
    assert three_profile.is_cold_start is False

    # All neutral (score == 3.0) -> safe zero denominator handling
    neutral = [
        {"item_id": "1", "item_name": "Neutral", "item_tags": ["tag1"], "score": 3.0, "timestamp": ref_time.isoformat()},
        {"item_id": "2", "item_name": "Neutral 2", "item_tags": ["tag2"], "score": 3.0, "timestamp": ref_time.isoformat()},
        {"item_id": "3", "item_name": "Neutral 3", "item_tags": ["tag3"], "score": 3.0, "timestamp": ref_time.isoformat()},
    ]
    neutral_profile = build_user_content_profile(neutral, reference_time=ref_time)
    assert neutral_profile.is_cold_start is False
    assert neutral_profile.user_vector == {}


# ----------------------------------------------------------------------
# 3. Tools + Dynamic Feedback + Hybrid LangGraph Agent Tests
# ----------------------------------------------------------------------


def test_langchain_tools_bound_to_kb(temp_kb: UserKnowledgeBase) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)
    tools = {t.name: t for t in create_user_agent_tools(kb=temp_kb)}

    assert set(tools.keys()) == {
        "get_user_profile",
        "analyze_user_behavior_and_vector",
        "retrieve_episodic_memory",
        "handle_cold_start_check",
    }

    cold_warm = json.loads(tools["handle_cold_start_check"].invoke({"user_id": "ecom_warm_1"}))
    assert cold_warm["is_cold_start"] is False
    assert cold_warm["interaction_count"] >= 3

    cold_new = json.loads(tools["handle_cold_start_check"].invoke({"user_id": "ecom_cold_1"}))
    assert cold_new["is_cold_start"] is True
    assert cold_new["interaction_count"] == 0

    prof = json.loads(tools["get_user_profile"].invoke({"user_id": "ecom_warm_1"}))
    assert prof["found"] is True
    assert "budget <= $250" in prof["constraints"]

    vec_data = json.loads(tools["analyze_user_behavior_and_vector"].invoke({"user_id": "ecom_warm_1"}))
    assert len(vec_data["user_vector"]) > 0
    assert "wireless" in vec_data["top_positive_tags"]

    epi = json.loads(
        tools["retrieve_episodic_memory"].invoke(
            {"user_id": "ecom_warm_1", "query": "matte black desk accessories"}
        )
    )
    assert epi["count"] >= 1


@pytest.mark.parametrize(
    ("domain", "user_id", "query", "expected_pos_tag", "expected_stored_constraint"),
    [
        (
            "ecommerce",
            "ecom_warm_1",
            "I need a portable travel keyboard under $180 with no loud clicks",
            "wireless",
            "no wired peripherals",
        ),
        (
            "movies",
            "movie_warm_1",
            "Recommend a smart sci-fi thriller under 120 minutes with no jump scares",
            "sci-fi",
            "no jump-scare horror",
        ),
    ],
)
def test_hybrid_user_agent_warm_user_across_domains(
    temp_kb: UserKnowledgeBase,
    domain: str,
    user_id: str,
    query: str,
    expected_pos_tag: str,
    expected_stored_constraint: str,
) -> None:
    seed_domain_data(temp_kb, domain, reset=True)
    request = UserAgentRequest(
        request_id=f"req-{domain}-warm",
        user_id=user_id,
        session_id="sess-01",
        query=query,
        use_history=True,
    )

    response = run_user_agent(request, kb=temp_kb, llm=FakeDecisionLLM())

    assert isinstance(response, UserAgentResponse)
    assert response.request_id == request.request_id
    assert response.user_id == user_id
    assert response.is_cold_start is False
    assert response.profile_summary
    assert expected_pos_tag in [p.lower() for p in response.long_term_preferences]
    assert len(response.short_term_preferences) > 0
    assert len(response.negative_preferences) > 0
    assert expected_stored_constraint in response.hard_constraints
    assert len(response.user_vector) > 0
    assert len(response.top_keywords) > 0
    assert len(response.episodic_notes) > 0
    assert len(response.reasoning_trace) >= 3

    # Verify clean Pydantic v2 JSON round-trip serialization
    restored = UserAgentResponse.model_validate_json(response.model_dump_json())
    assert restored == response


def test_hybrid_user_agent_cold_start_and_dynamic_feedback_transition(
    temp_kb: UserKnowledgeBase,
) -> None:
    seed_domain_data(temp_kb, "movies", reset=True)

    # 1. Cold-start user initially has 0 interactions
    req_before = UserAgentRequest(
        request_id="req-cold-1",
        user_id="movie_cold_1",
        session_id="sess-cold",
        query="Looking for an inspiring sports documentary under 100 minutes, no sad ending",
        use_history=True,
    )
    resp_before = run_user_agent(req_before, kb=temp_kb, llm=FakeDecisionLLM())
    assert resp_before.is_cold_start is True
    assert resp_before.user_vector == {}
    assert resp_before.episodic_notes == []
    assert len(resp_before.short_term_preferences) > 0

    # 2. Feedback Agent sends 3 feedback events -> user transitions to Warm!
    events = [
        FeedbackEvent(
            user_id="movie_cold_1",
            item_id="m_f1",
            item_name="Marathon of Hope",
            item_tags=["documentary", "sports", "inspiring"],
            score=5.0,
            feedback_text="Loved the uplifting athletic journey!",
            new_constraint="runtime <= 110 minutes",
        ),
        FeedbackEvent(
            user_id="movie_cold_1",
            item_id="m_f2",
            item_name="Peak Climbers",
            item_tags=["documentary", "adventure", "inspiring"],
            score=4.8,
            feedback_text="Breathtaking real-life cinematography.",
        ),
        FeedbackEvent(
            user_id="movie_cold_1",
            item_id="m_f3",
            item_name="Midnight Haunting",
            item_tags=["horror", "supernatural"],
            score=1.2,
            feedback_text="Disliked the dark horror tone.",
            new_constraint="no horror",
        ),
    ]
    for ev in events:
        update_user_feedback(ev, kb=temp_kb)

    # 3. Re-run User Agent -> now warm, vector & constraints & episodic notes populated!
    req_after = UserAgentRequest(
        request_id="req-cold-2",
        user_id="movie_cold_1",
        session_id="sess-cold",
        query="Any uplifting real-life documentary for tonight?",
        use_history=True,
    )
    resp_after = run_user_agent(req_after, kb=temp_kb, llm=FakeDecisionLLM())
    assert resp_after.is_cold_start is False
    assert "documentary" in [t.lower() for t in resp_after.long_term_preferences]
    assert "horror" in [t.lower() for t in resp_after.negative_preferences]
    assert "runtime <= 110 minutes" in resp_after.hard_constraints
    assert "no horror" in resp_after.hard_constraints
    assert resp_after.user_vector.get("documentary", 0.0) > 0.0
    assert resp_after.user_vector.get("horror", 0.0) < 0.0
    assert len(resp_after.episodic_notes) >= 1


def test_hybrid_user_agent_use_history_false(temp_kb: UserKnowledgeBase) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)
    req = UserAgentRequest(
        request_id="req-no-hist",
        user_id="ecom_warm_1",
        session_id="sess-incognito",
        query="Gift ideas for kids under $50 with colorful blocks",
        use_history=False,
    )
    resp = run_user_agent(req, kb=temp_kb, llm=FakeDecisionLLM())
    assert resp.user_vector == {}
    assert resp.episodic_notes == []
    assert resp.long_term_preferences == []
    assert len(resp.short_term_preferences) > 0


# ----------------------------------------------------------------------
# 4. Resilience Tests: Retry (2s -> 4s), Model Failover, Offline Fallback
# ----------------------------------------------------------------------


class _FakeHTTPStatusError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class _FlakyLLM:
    """Mock LLM that fails a specified number of times with a status code before delegating."""

    def __init__(self, model_name: str, failures_before_success: int, status_code: int = 503) -> None:
        self.model_name = model_name
        self.failures_remaining = failures_before_success
        self.status_code = status_code
        self.call_count = 0
        self._delegate = FakeDecisionLLM()

    def bind_tools(self, tools: list[Any]) -> "_FlakyLLM":
        self._delegate.bind_tools(tools)
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.call_count += 1
        if self.failures_remaining > 0:
            self.failures_remaining -= 1
            raise _FakeHTTPStatusError(
                self.status_code,
                f"Error code: {self.status_code} - model {self.model_name} overloaded",
            )
        return self._delegate.invoke(messages)


def test_resilient_retry_backoff_and_model_failover(temp_kb: UserKnowledgeBase) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)
    sleep_calls: list[float] = []

    # Primary model always returns 503 (exhausts 1 initial + 2 retries -> 2s, 4s),
    # then router switches to fallback model which succeeds after 1 transient 429 retry (2s).
    primary_llm = _FlakyLLM("gemini-flash-latest", failures_before_success=99, status_code=503)
    fallback_llm = _FlakyLLM("gemini-flash-lite-latest", failures_before_success=1, status_code=429)
    models = {
        "gemini-flash-latest": primary_llm,
        "gemini-flash-lite-latest": fallback_llm,
    }

    router = ResilientLLMRouter(
        candidate_models=["gemini-flash-latest", "gemini-flash-lite-latest"],
        llm_factory=lambda name: models[name],
        retry_delays=(2.0, 4.0),
        sleep_fn=sleep_calls.append,
    )

    req = UserAgentRequest(
        request_id="req-failover",
        user_id="ecom_warm_1",
        query="Need a compact wireless keyboard under $180",
        use_history=True,
    )
    resp = run_user_agent(req, kb=temp_kb, router=router)

    assert isinstance(resp, UserAgentResponse)
    assert resp.is_cold_start is False
    assert primary_llm.call_count == 3  # 1 initial + 2 retries
    assert sleep_calls == [2.0, 4.0, 2.0]  # 2s->4s on primary, then 2s on fallback
    assert any("LLM Failover" in line and "gemini-flash-lite-latest" in line for line in resp.reasoning_trace)
    assert len(resp.user_vector) > 0


def test_resilient_offline_fallback_when_all_models_fail(temp_kb: UserKnowledgeBase) -> None:
    seed_domain_data(temp_kb, "movies", reset=True)
    sleep_calls: list[float] = []

    broken_models = {
        "model-a": _FlakyLLM("model-a", failures_before_success=99, status_code=503),
        "model-b": _FlakyLLM("model-b", failures_before_success=99, status_code=502),
    }

    router = ResilientLLMRouter(
        candidate_models=["model-a", "model-b"],
        llm_factory=lambda name: broken_models[name],
        retry_delays=(2.0, 4.0),
        sleep_fn=sleep_calls.append,
    )

    req = UserAgentRequest(
        request_id="req-all-down",
        user_id="movie_warm_1",
        query="Smart sci-fi thriller under 120 minutes",
        use_history=True,
    )
    resp = run_user_agent(req, kb=temp_kb, router=router)

    assert isinstance(resp, UserAgentResponse)
    assert resp.is_cold_start is False
    assert sleep_calls == [2.0, 4.0, 2.0, 4.0]
    assert any("[Offline Fallback]" in line and "503" in line and "502" in line for line in resp.reasoning_trace)
    assert "sci-fi" in [t.lower() for t in resp.long_term_preferences]
    assert len(resp.user_vector) > 0


def test_resolve_candidate_models_deduplication(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "gemini-flash-lite-latest")
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "gemini-flash-lite-latest, gemma-4-31b-it, gemini-2.5-flash")
    assert resolve_candidate_models() == [
        "gemini-flash-lite-latest",
        "gemma-4-31b-it",
        "gemini-2.5-flash",
    ]


# ----------------------------------------------------------------------
# 5. Phase 1 Tests: Context-Aware Constraints, Hard/Soft Separation & Validation
# ----------------------------------------------------------------------


class _ScriptedSynthesisLLM:
    """Mock LLM that executes normal tool calls and returns a scripted final text response."""

    def __init__(self, final_content: str) -> None:
        self._final_content = final_content
        self._delegate = FakeDecisionLLM()

    def bind_tools(self, tools: list[Any]) -> "_ScriptedSynthesisLLM":
        self._delegate.bind_tools(tools)
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        msg = self._delegate.invoke(messages)
        if getattr(msg, "tool_calls", None):
            return msg
        return AIMessage(content=self._final_content)


def test_phase1_budget_conflict_overrides_historical_without_fx_conversion(
    temp_kb: UserKnowledgeBase,
) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)
    stored_before = list(temp_kb.get_user("ecom_warm_1")["constraints"])

    # Even if an LLM mistakenly includes both historical budget and query budget,
    # Phase 1 post-validation must drop the conflicting historical budget and keep VND exact.
    scripted = json.dumps(
        {
            "profile_summary": "Warm user looking for a smartphone under 2,000,000 VND.",
            "long_term_preferences": ["wireless", "minimalist"],
            "short_term_preferences": ["smartphone"],
            "negative_preferences": ["bulky"],
            "hard_constraints": ["price < 2000000 VND", "budget <= $250"],
            "retained_stored_constraints": ["budget <= $250"],
            "dropped_stored_constraints": ["no wired peripherals"],
            "top_keywords": ["smartphone"],
            "reasoning_summary": "Query specifies VND budget.",
        }
    )
    req = UserAgentRequest(
        request_id="req-p1-budget",
        user_id="ecom_warm_1",
        query="tìm cho tôi 1 điện thoại dưới 2 triệu",
        use_history=True,
    )
    resp = run_user_agent(req, kb=temp_kb, llm=_ScriptedSynthesisLLM(scripted))

    assert "price < 2000000 VND" in resp.hard_constraints
    assert "budget <= $250" not in resp.hard_constraints
    # No currency conversion to USD
    assert not any("usd" in c.lower() or "$" in c for c in resp.hard_constraints)
    # Long-term SQLite profile must NOT be mutated by a single session query
    assert temp_kb.get_user("ecom_warm_1")["constraints"] == stored_before


def test_phase1_irrelevant_historical_constraint_dropped_on_category_switch(
    temp_kb: UserKnowledgeBase,
) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)
    req = UserAgentRequest(
        request_id="req-p1-cat-switch",
        user_id="ecom_warm_1",
        query="tim cho toi 1 dien thoai duoi 2 trieu",
        use_history=True,
    )
    resp = run_user_agent(req, kb=temp_kb, llm=FakeDecisionLLM())

    assert "price < 2000000 VND" in resp.hard_constraints
    assert "budget <= $250" not in resp.hard_constraints
    assert "no wired peripherals" not in resp.hard_constraints
    # Long-term preferences remain preserved in the long-term field
    assert "wireless" in [p.lower() for p in resp.long_term_preferences]


def test_phase1_relevant_non_conflicting_historical_constraint_retained(
    temp_kb: UserKnowledgeBase,
) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)
    req = UserAgentRequest(
        request_id="req-p1-relevant",
        user_id="ecom_warm_1",
        query="I need a compact wireless keyboard under $180",
        use_history=True,
    )
    resp = run_user_agent(req, kb=temp_kb, llm=FakeDecisionLLM())

    assert "price < 180 USD" in resp.hard_constraints
    assert "no wired peripherals" in resp.hard_constraints
    assert "budget <= $250" not in resp.hard_constraints


def test_phase1_hard_constraints_vs_soft_preferences_separation(
    temp_kb: UserKnowledgeBase,
) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)
    # Simulate an LLM accidentally leaking English & Vietnamese soft preferences into hard_constraints
    scripted = json.dumps(
        {
            "profile_summary": "User seeking a smartphone under 2,000,000 VND.",
            "long_term_preferences": ["minimalist"],
            "short_term_preferences": ["smartphone"],
            "negative_preferences": [],
            "hard_constraints": [
                "price < 2000000 VND",
                "không lấy hàng cũ",
                "no wired peripherals where possible",
                "avoid clutter",
                "ưu tiên pin trâu nếu có thể",
                "hạn chế máy nặng",
                "ideally matte black",
            ],
            "top_keywords": ["smartphone"],
            "reasoning_summary": "Mixed hard and soft items to test business guard.",
        },
        ensure_ascii=False,
    )
    req = UserAgentRequest(
        request_id="req-p1-hard-soft",
        user_id="ecom_warm_1",
        query="tìm cho tôi 1 điện thoại dưới 2 triệu, ưu tiên pin trâu nếu có thể, không lấy hàng cũ",
        use_history=True,
    )
    resp = run_user_agent(req, kb=temp_kb, llm=_ScriptedSynthesisLLM(scripted))

    # Strict hard constraints stay
    assert "price < 2000000 VND" in resp.hard_constraints
    assert "không lấy hàng cũ" in resp.hard_constraints

    # Soft positive & soft negative phrases must NOT stay in hard_constraints
    for soft_item in (
        "no wired peripherals where possible",
        "avoid clutter",
        "ưu tiên pin trâu nếu có thể",
        "hạn chế máy nặng",
        "ideally matte black",
    ):
        assert soft_item not in resp.hard_constraints

    # Demoted to the right preference buckets
    assert "ưu tiên pin trâu nếu có thể" in resp.short_term_preferences
    assert "ideally matte black" in resp.short_term_preferences
    assert "no wired peripherals where possible" in resp.negative_preferences
    assert "avoid clutter" in resp.negative_preferences
    assert "hạn chế máy nặng" in resp.negative_preferences


def test_phase1_vietnamese_with_diacritics_query(temp_kb: UserKnowledgeBase) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)
    req = UserAgentRequest(
        request_id="req-p1-vi-diacritics",
        user_id="ecom_warm_1",
        query="tìm cho tôi 1 điện thoại dưới 2 triệu, ưu tiên pin trâu, không lấy hàng cũ",
        use_history=True,
    )
    resp = run_user_agent(req, kb=temp_kb, llm=FakeDecisionLLM())

    assert "price < 2000000 VND" in resp.hard_constraints
    assert "không lấy hàng cũ" in resp.hard_constraints
    assert "budget <= $250" not in resp.hard_constraints
    assert "no wired peripherals" not in resp.hard_constraints
    assert any("pin trâu" in p.lower() for p in resp.short_term_preferences)
    assert not any("pin trâu" in c.lower() for c in resp.hard_constraints)


def test_phase1_vietnamese_without_diacritics_query(temp_kb: UserKnowledgeBase) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)
    req = UserAgentRequest(
        request_id="req-p1-vi-nodiacritics",
        user_id="ecom_warm_1",
        query="tim cho toi 1 dien thoai duoi 2 trieu, uu tien pin trau, khong qua 200g",
        use_history=True,
    )
    resp = run_user_agent(req, kb=temp_kb, llm=FakeDecisionLLM())

    assert "price < 2000000 VND" in resp.hard_constraints
    assert "weight <= 200g" in resp.hard_constraints
    assert "budget <= $250" not in resp.hard_constraints
    assert "no wired peripherals" not in resp.hard_constraints
    assert any("pin trau" in p.lower() for p in resp.short_term_preferences)


def test_phase1_malformed_json_output_triggers_safe_fallback(temp_kb: UserKnowledgeBase) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)
    req = UserAgentRequest(
        request_id="req-p1-bad-json",
        user_id="ecom_warm_1",
        query="tim cho toi 1 dien thoai duoi 2 trieu",
        use_history=True,
    )
    resp = run_user_agent(
        req,
        kb=temp_kb,
        llm=_ScriptedSynthesisLLM("Sorry, I cannot process this request due to policy. {broken json"),
    )

    assert isinstance(resp, UserAgentResponse)
    assert "price < 2000000 VND" in resp.hard_constraints
    assert "budget <= $250" not in resp.hard_constraints
    assert "no wired peripherals" not in resp.hard_constraints
    assert "Sorry" not in resp.profile_summary
    assert any("[Validation Error]" in line for line in resp.reasoning_trace)


def test_phase1_wrong_type_json_output_rejected_by_pydantic(temp_kb: UserKnowledgeBase) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)
    wrong_type_json = json.dumps(
        {
            "profile_summary": 12345,
            "hard_constraints": "price < 2000000 VND",
            "short_term_preferences": [1, {"bad": True}],
        }
    )

    # Direct Pydantic schema check
    with pytest.raises(Exception):
        LLMSynthesisOutput.model_validate(json.loads(wrong_type_json))

    req = UserAgentRequest(
        request_id="req-p1-wrong-type",
        user_id="ecom_warm_1",
        query="tim cho toi 1 dien thoai duoi 2 trieu",
        use_history=True,
    )
    resp = run_user_agent(req, kb=temp_kb, llm=_ScriptedSynthesisLLM(wrong_type_json))

    assert isinstance(resp, UserAgentResponse)
    assert "price < 2000000 VND" in resp.hard_constraints
    assert "budget <= $250" not in resp.hard_constraints
    assert "no wired peripherals" not in resp.hard_constraints
    assert any("[Validation Error]" in line for line in resp.reasoning_trace)


def test_phase1_fallback_does_not_invent_or_blindly_merge_historical_constraints(
    temp_kb: UserKnowledgeBase,
) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)
    broken_models = {
        "model-a": _FlakyLLM("model-a", failures_before_success=99, status_code=503),
    }
    router = ResilientLLMRouter(
        candidate_models=["model-a"],
        llm_factory=lambda name: broken_models[name],
        retry_delays=(0.0, 0.0),
    )

    req = UserAgentRequest(
        request_id="req-p1-fallback-safe",
        user_id="ecom_warm_1",
        query="tim cho toi 1 dien thoai duoi 2 trieu",
        use_history=True,
    )
    resp = run_user_agent(req, kb=temp_kb, router=router)

    assert isinstance(resp, UserAgentResponse)
    assert "price < 2000000 VND" in resp.hard_constraints
    assert "budget <= $250" not in resp.hard_constraints
    assert "no wired peripherals" not in resp.hard_constraints
    assert any("[Offline Fallback]" in line for line in resp.reasoning_trace)


def test_phase1_use_history_false_excludes_all_historical_constraints_and_data(
    temp_kb: UserKnowledgeBase,
) -> None:
    seed_domain_data(temp_kb, "ecommerce", reset=True)
    # Even if an LLM mistakenly emits a stored constraint while use_history=False, guard strips it
    scripted = json.dumps(
        {
            "profile_summary": "Session-only request for a budget smartphone.",
            "long_term_preferences": ["wireless"],
            "short_term_preferences": ["smartphone"],
            "negative_preferences": [],
            "hard_constraints": ["price < 2000000 VND", "budget <= $250", "no wired peripherals"],
            "top_keywords": ["smartphone"],
            "reasoning_summary": "Session-only synthesis.",
        }
    )
    req = UserAgentRequest(
        request_id="req-p1-no-hist",
        user_id="ecom_warm_1",
        query="tìm điện thoại dưới 2 triệu",
        use_history=False,
    )
    resp = run_user_agent(req, kb=temp_kb, llm=_ScriptedSynthesisLLM(scripted))

    assert resp.user_vector == {}
    assert resp.episodic_notes == []
    assert resp.long_term_preferences == []
    assert resp.hard_constraints == ["price < 2000000 VND"]
