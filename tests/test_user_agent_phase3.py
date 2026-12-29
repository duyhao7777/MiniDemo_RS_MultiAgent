"""Unit tests for Đợt 3: SharedTfidfVectorAdapter & opt-in run_user_agent projection."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from agents.user_agent import (
    LocalHashingEmbeddingFunction,
    SharedTfidfVectorAdapter,
    UserAgentRequest,
    UserKnowledgeBase,
    run_user_agent,
)
from tests.test_user_agent import FakeDecisionLLM


def _write_mock_artifact(tmp_path: Path) -> tuple[Path, dict]:
    corpus = [
        "dầu gội thảo mộc cho tóc dầu kiểm soát bã nhờn",
        "kem dưỡng ẩm da nhạy cảm không mùi dịu nhẹ",
        "son môi lì đỏ đất lâu trôi mịn mượt",
    ]
    text_config = {
        "ngram_range": [1, 2],
        "lowercase": True,
        "strip_accents": "unicode",
        "token_pattern": r"(?u)\b(?:[^\W\d_][\w]*)\b",
        "sublinear_tf": True,
        "max_df": 0.9,
        "min_df": 1,
    }
    vec = TfidfVectorizer(**{**text_config, "ngram_range": tuple(text_config["ngram_range"])})
    vec.fit(corpus)
    vocab = [term for term, _ in sorted(vec.vocabulary_.items(), key=lambda pair: pair[1])]
    idf = [float(val) for val in vec.idf_]

    artifact = {
        "version": 1,
        "vector_space_id": "mockspace1234567",
        "text_config": text_config,
        "vocabulary": vocab,
        "idf": idf,
    }
    path = tmp_path / "item_vector_space.json"
    path.write_text(json.dumps(artifact, ensure_ascii=False), encoding="utf-8")
    return path, artifact


# ----------------------------------------------------------------------
# 1. SharedTfidfVectorAdapter loading, analyzer parity & L2 normalization
# ----------------------------------------------------------------------


def test_shared_vector_adapter_preserves_vietnamese_d_and_l2_norm(tmp_path: Path) -> None:
    artifact_path, artifact = _write_mock_artifact(tmp_path)
    adapter = SharedTfidfVectorAdapter.from_artifact_file(artifact_path)

    assert adapter.vector_space_id == "mockspace1234567"
    assert adapter.dim == len(artifact["vocabulary"])

    # Vietnamese `đ` is preserved by strip_accents="unicode"; hyphen split; leading digits ignored
    encoded = adapter.encode_text("son-môi 2026 đỏ đất")
    assert len(encoded) > 0
    assert set(encoded.keys()).issubset(set(artifact["vocabulary"]))
    assert "đo" in encoded  # `đỏ` -> `đo` (keeps `đ`)
    assert "đat" in encoded  # `đất` -> `đat` (keeps `đ`)
    assert "son" in encoded and "moi" in encoded
    assert not any(tok.startswith("2026") for tok in encoded)

    # L2 norm == 1.0
    l2_norm = math.sqrt(sum(v * v for v in encoded.values()))
    assert l2_norm == pytest.approx(1.0, abs=1e-4)

    # Empty or OOV inputs return {}
    assert adapter.encode_text("") == {}
    assert adapter.encode_text("   ") == {}
    assert adapter.encode_text("xyzunknownbrand 9999") == {}


# ----------------------------------------------------------------------
# 2. Strict artifact validation
# ----------------------------------------------------------------------


def test_shared_vector_adapter_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        SharedTfidfVectorAdapter.from_artifact_file(tmp_path / "does_not_exist.json")

    with pytest.raises(ValueError, match="missing required fields"):
        SharedTfidfVectorAdapter.from_artifact_dict({"version": 1})

    with pytest.raises(ValueError, match="same length"):
        SharedTfidfVectorAdapter.from_artifact_dict(
            {
                "version": 1,
                "vector_space_id": "bad_len",
                "text_config": {"ngram_range": [1, 2]},
                "vocabulary": ["a", "b"],
                "idf": [1.0],
            }
        )

    with pytest.raises(ValueError, match="non-empty list"):
        SharedTfidfVectorAdapter.from_artifact_dict(
            {
                "version": 1,
                "vector_space_id": "empty_vocab",
                "text_config": {"ngram_range": [1, 2]},
                "vocabulary": [],
                "idf": [],
            }
        )


# ----------------------------------------------------------------------
# 3. project_user_profile: time-decay and tag_boost in shared space
# ----------------------------------------------------------------------


def test_shared_vector_adapter_project_user_profile_time_decay_and_tag_boost(
    tmp_path: Path,
) -> None:
    artifact_path, artifact = _write_mock_artifact(tmp_path)
    adapter = SharedTfidfVectorAdapter.from_artifact_file(artifact_path)
    ref_time = datetime(2026, 12, 29, tzinfo=timezone.utc)

    interactions = [
        {
            "item_id": "p1",
            "item_name": "dầu gội",
            "item_tags": ["thảo mộc", "tóc dầu"],
            "score": 5.0,
            "timestamp": (ref_time - timedelta(days=1)).isoformat(),
        },
        {
            "item_id": "p2",
            "item_name": "kem dưỡng ẩm",
            "item_tags": ["dịu nhẹ"],
            "score": 5.0,
            "timestamp": (ref_time - timedelta(days=150)).isoformat(),
        },
        {
            "item_id": "p3",
            "item_name": "son môi",
            "item_tags": ["đỏ đất"],
            "score": 1.0,
            "timestamp": (ref_time - timedelta(days=2)).isoformat(),
        },
    ]

    signed_vec = adapter.project_user_profile(
        interactions,
        decay_lambda=0.05,
        tag_boost=2,
        reference_time=ref_time,
    )
    assert set(signed_vec.keys()).issubset(set(artifact["vocabulary"]))
    assert math.sqrt(sum(v * v for v in signed_vec.values())) == pytest.approx(1.0, abs=1e-4)
    # Recent positive dominates heavily decayed old positive
    assert signed_vec["dau"] > signed_vec.get("kem", 0.0) > 0.0
    # Negative recent interaction produces negative weight
    assert signed_vec["son"] < 0.0

    # tag_boost > 1 raises tag importance relative to item_name tokens
    base_vec = adapter.project_user_profile(interactions[:1], tag_boost=1, reference_time=ref_time)
    boosted_vec = adapter.project_user_profile(interactions[:1], tag_boost=4, reference_time=ref_time)
    assert (boosted_vec["thao"] / boosted_vec["goi"]) > (base_vec["thao"] / base_vec["goi"])

    # positive_only=True yields strictly positive L2-normalized vector
    pos_vec = adapter.project_user_profile(interactions, positive_only=True, reference_time=ref_time)
    assert all(v > 0.0 for v in pos_vec.values())
    assert "son" not in pos_vec
    assert math.sqrt(sum(v * v for v in pos_vec.values())) == pytest.approx(1.0, abs=1e-4)


# ----------------------------------------------------------------------
# 4. Opt-in integration with run_user_agent()
# ----------------------------------------------------------------------


def test_run_user_agent_opt_in_vector_space_projection(tmp_path: Path) -> None:
    artifact_path, artifact = _write_mock_artifact(tmp_path)
    kb = UserKnowledgeBase(
        db_path=tmp_path / "optin_kb.db",
        chroma_path=None,
        collection_name=f"optin_{tmp_path.name}",
        embedding_function=LocalHashingEmbeddingFunction(),
        use_ephemeral_chroma=True,
    )
    kb.upsert_user(user_id="u_cosmetic", preferences={"liked": ["dịu nhẹ"]})
    for idx, (name, tags, score) in enumerate(
        [
            ("Dầu gội thảo mộc", ["tóc dầu", "thảo mộc"], 5.0),
            ("Kem dưỡng ẩm", ["da nhạy cảm", "không mùi"], 4.8),
            ("Son môi lì", ["đỏ đất"], 1.5),
        ]
    ):
        kb.add_interaction(
            user_id="u_cosmetic",
            item_id=f"c{idx}",
            item_name=name,
            item_tags=tags,
            action="rating",
            score=score,
        )

    req = UserAgentRequest(
        request_id="req-optin-1",
        user_id="u_cosmetic",
        query="tìm dầu gội dịu nhẹ",
        use_history=True,
    )

    # Without artifact -> standalone backward-compatible mode (`vector_space_id is None`)
    resp_local = run_user_agent(req, kb=kb, llm=FakeDecisionLLM())
    assert resp_local.vector_space_id is None
    assert len(resp_local.user_vector) > 0

    # With artifact -> projected into shared vector space
    resp_shared = run_user_agent(
        req,
        kb=kb,
        llm=FakeDecisionLLM(),
        vector_space_artifact_path=artifact_path,
    )
    assert resp_shared.vector_space_id == "mockspace1234567"
    assert len(resp_shared.user_vector) > 0
    assert set(resp_shared.user_vector.keys()).issubset(set(artifact["vocabulary"]))
    assert any("[Vector Adapter]" in line for line in resp_shared.reasoning_trace)
