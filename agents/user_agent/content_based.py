"""Domain-agnostic Content-Based User Profiling with Weighted TF-IDF and Time-Decay.

Mathematical formulation:
    w_i = (score_i - 3.0) * exp(-decay_lambda * days_since_interaction_i)
    user_vector = sum(w_i * v_i) / sum(|w_i|)

Where:
    - v_i is the TF-IDF representation of `item_name + item_tags` for interaction i.
    - score_i is in [1.0, 5.0] with 3.0 as the neutral pivot.
    - days_since_interaction_i >= 0 is the elapsed time in days from the interaction timestamp.
    - Users with fewer than `cold_start_threshold` (default: 3) interactions are flagged
      with `is_cold_start = True`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

COLD_START_MIN_INTERACTIONS = 3
DEFAULT_DECAY_LAMBDA = 0.02


@dataclass
class ContentProfileResult:
    """Result container produced by the Content-Based User Profiler."""

    is_cold_start: bool
    interaction_count: int
    user_vector: dict[str, float] = field(default_factory=dict)
    top_positive_tags: list[str] = field(default_factory=list)
    top_negative_tags: list[str] = field(default_factory=list)
    top_keywords: list[str] = field(default_factory=list)
    tag_scores: dict[str, float] = field(default_factory=dict)
    interaction_weights: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_cold_start": self.is_cold_start,
            "interaction_count": self.interaction_count,
            "user_vector": self.user_vector,
            "top_positive_tags": self.top_positive_tags,
            "top_negative_tags": self.top_negative_tags,
            "top_keywords": self.top_keywords,
            "tag_scores": self.tag_scores,
            "interaction_weights": self.interaction_weights,
        }


def _parse_timestamp(ts_value: Any, fallback: datetime) -> datetime:
    """Parse an ISO-8601 timestamp string or datetime into a timezone-aware UTC datetime."""
    if isinstance(ts_value, datetime):
        return ts_value if ts_value.tzinfo is not None else ts_value.replace(tzinfo=timezone.utc)
    if isinstance(ts_value, str) and ts_value.strip():
        normalized = ts_value.strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(normalized)
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return fallback


def compute_time_decay_weight(
    score: float,
    days_since_interaction: float,
    decay_lambda: float = DEFAULT_DECAY_LAMBDA,
) -> float:
    """Compute the signed time-decayed weight for a single interaction.

    w_i = (score - 3.0) * exp(-decay_lambda * max(0.0, days_since_interaction))
    """
    clamped_days = max(0.0, float(days_since_interaction))
    return float((float(score) - 3.0) * math.exp(-float(decay_lambda) * clamped_days))


def _normalize_tags(raw_tags: Any) -> list[str]:
    """Normalize raw tags into a clean list of non-empty strings."""
    if not raw_tags:
        return []
    if isinstance(raw_tags, str):
        return [t.strip() for t in raw_tags.split(",") if t.strip()]
    return [str(t).strip() for t in raw_tags if str(t).strip()]


def _build_item_document(
    item_name: str,
    item_tags: Sequence[str],
    tag_boost: int = 1,
) -> str:
    """Represent an item by combining item_name and item_tags for TF-IDF vectorization.

    When `tag_boost > 1`, each tag is repeated `tag_boost` times so semantic tags
    receive higher TF weight than unique brand/model tokens in `item_name`.
    Default `tag_boost = 1` preserves exact baseline TF-IDF weighting.
    """
    boost = max(1, int(tag_boost))
    parts: list[str] = []
    if item_name:
        parts.append(str(item_name).strip())
    for tag in item_tags:
        cleaned = str(tag).strip()
        if cleaned:
            parts.extend([cleaned] * boost)
    return " ".join(parts)


class ContentBasedProfiler:
    """Pure Python (scikit-learn + numpy) Content-Based User Profiler."""

    def __init__(
        self,
        decay_lambda: float = DEFAULT_DECAY_LAMBDA,
        cold_start_threshold: int = COLD_START_MIN_INTERACTIONS,
        top_k_tags: int = 8,
        top_k_keywords: int = 10,
        max_vector_features: int = 30,
        tag_boost: int = 1,
    ) -> None:
        self.decay_lambda = float(decay_lambda)
        self.cold_start_threshold = int(cold_start_threshold)
        self.top_k_tags = int(top_k_tags)
        self.top_k_keywords = int(top_k_keywords)
        self.max_vector_features = int(max_vector_features)
        self.tag_boost = max(1, int(tag_boost))

    def build_profile(
        self,
        interactions: Sequence[dict[str, Any]],
        reference_time: Optional[datetime] = None,
    ) -> ContentProfileResult:
        """Compute the weighted TF-IDF user vector and tag preferences from interactions."""
        interaction_count = len(interactions)
        is_cold_start = interaction_count < self.cold_start_threshold

        if interaction_count == 0:
            return ContentProfileResult(
                is_cold_start=True,
                interaction_count=0,
            )

        now_utc = reference_time or datetime.now(timezone.utc)
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)

        documents: list[str] = []
        weights: list[float] = []
        parsed_tags_per_item: list[list[str]] = []
        weight_details: list[dict[str, Any]] = []

        for item in interactions:
            item_name = str(item.get("item_name", "")).strip()
            tags = _normalize_tags(item.get("item_tags", []))
            score = float(item.get("score", 3.0))
            ts = _parse_timestamp(item.get("timestamp"), fallback=now_utc)
            days_since = max(0.0, (now_utc - ts).total_seconds() / 86400.0)
            w_i = compute_time_decay_weight(score, days_since, self.decay_lambda)

            documents.append(_build_item_document(item_name, tags, tag_boost=self.tag_boost))
            weights.append(w_i)
            parsed_tags_per_item.append(tags)
            weight_details.append(
                {
                    "item_id": item.get("item_id", ""),
                    "item_name": item_name,
                    "score": score,
                    "days_since": round(days_since, 2),
                    "weight": round(w_i, 6),
                }
            )

        weights_arr = np.asarray(weights, dtype=np.float64)
        abs_weight_sum = float(np.sum(np.abs(weights_arr)))

        if abs_weight_sum == 0.0:
            # All interactions were neutral (score == 3.0)
            return ContentProfileResult(
                is_cold_start=is_cold_start,
                interaction_count=interaction_count,
                interaction_weights=weight_details,
            )

        # Build TF-IDF matrix over `item_name + item_tags`
        # Token pattern keeps hyphenated tags (e.g., "sci-fi", "noise-cancelling") intact.
        token_pattern = r"(?u)\b\w[\w-]*\b"
        vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=token_pattern,
            stop_words="english",
        )
        try:
            tfidf_matrix = vectorizer.fit_transform(documents)
        except ValueError:
            # Fallback if all tokens were removed as English stop words
            vectorizer = TfidfVectorizer(
                lowercase=True,
                token_pattern=token_pattern,
            )
            try:
                tfidf_matrix = vectorizer.fit_transform(documents)
            except ValueError:
                tfidf_matrix = None

        user_vector: dict[str, float] = {}
        top_keywords: list[str] = []

        if tfidf_matrix is not None and tfidf_matrix.shape[1] > 0:
            dense_matrix = tfidf_matrix.toarray().astype(np.float64)
            # user_vector = sum(w_i * v_i) / sum(|w_i|)
            weighted_vec = (weights_arr @ dense_matrix) / abs_weight_sum
            feature_names = vectorizer.get_feature_names_out()

            feature_pairs = [
                (str(term), float(val))
                for term, val in zip(feature_names, weighted_vec)
                if abs(float(val)) > 1e-9
            ]
            feature_pairs.sort(key=lambda pair: abs(pair[1]), reverse=True)

            user_vector = {
                term: round(val, 4)
                for term, val in feature_pairs[: self.max_vector_features]
            }

            positive_features = sorted(
                [(term, val) for term, val in feature_pairs if val > 0.0],
                key=lambda pair: pair[1],
                reverse=True,
            )
            top_keywords = [term for term, _ in positive_features[: self.top_k_keywords]]

        # Aggregate canonical tag scores using the same normalized time-decayed weights
        raw_tag_scores: dict[str, float] = {}
        canonical_tag_display: dict[str, str] = {}
        for tags, w_i in zip(parsed_tags_per_item, weights):
            seen_in_item: set[str] = set()
            for tag in tags:
                key = tag.lower()
                if key in seen_in_item:
                    continue
                seen_in_item.add(key)
                canonical_tag_display.setdefault(key, tag)
                raw_tag_scores[key] = raw_tag_scores.get(key, 0.0) + w_i

        normalized_tag_scores = {
            canonical_tag_display[k]: round(v / abs_weight_sum, 4)
            for k, v in raw_tag_scores.items()
            if abs(v) > 1e-9
        }

        positive_tags = sorted(
            [(tag, val) for tag, val in normalized_tag_scores.items() if val > 0.0],
            key=lambda pair: pair[1],
            reverse=True,
        )
        negative_tags = sorted(
            [(tag, val) for tag, val in normalized_tag_scores.items() if val < 0.0],
            key=lambda pair: pair[1],
        )

        top_positive_tags = [tag for tag, _ in positive_tags[: self.top_k_tags]]
        top_negative_tags = [tag for tag, _ in negative_tags[: self.top_k_tags]]

        # Ensure top_keywords starts with the strongest positive tags/features without duplicates
        merged_keywords: list[str] = []
        seen_kw: set[str] = set()
        for kw in [*top_positive_tags, *top_keywords]:
            lw = kw.lower()
            if lw not in seen_kw:
                seen_kw.add(lw)
                merged_keywords.append(kw)
            if len(merged_keywords) >= self.top_k_keywords:
                break

        return ContentProfileResult(
            is_cold_start=is_cold_start,
            interaction_count=interaction_count,
            user_vector=user_vector,
            top_positive_tags=top_positive_tags,
            top_negative_tags=top_negative_tags,
            top_keywords=merged_keywords,
            tag_scores=normalized_tag_scores,
            interaction_weights=weight_details,
        )


def build_user_content_profile(
    interactions: Sequence[dict[str, Any]],
    *,
    decay_lambda: float = DEFAULT_DECAY_LAMBDA,
    reference_time: Optional[datetime] = None,
    cold_start_threshold: int = COLD_START_MIN_INTERACTIONS,
    top_k_tags: int = 8,
    top_k_keywords: int = 10,
    tag_boost: int = 1,
) -> ContentProfileResult:
    """Functional helper to compute a user's Content-Based TF-IDF + Time-Decay profile."""
    profiler = ContentBasedProfiler(
        decay_lambda=decay_lambda,
        cold_start_threshold=cold_start_threshold,
        top_k_tags=top_k_tags,
        top_k_keywords=top_k_keywords,
        tag_boost=tag_boost,
    )
    return profiler.build_profile(interactions=interactions, reference_time=reference_time)
