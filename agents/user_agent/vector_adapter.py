"""Optional shared TF-IDF vector space adapter for cross-agent alignment.

Standalone and dependency-light: uses only Python stdlib + `scikit-learn`.
Does NOT import `agents.item` or trigger any `.env` / LLM side effects.

Reads JSON artifacts matching the `item_vector_space.json` format:
    - `version` (int)
    - `vector_space_id` (str)
    - `text_config` (dict)
    - `vocabulary` (list[str])
    - `idf` (list[float])
"""

from __future__ import annotations

import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer

from agents.user_agent.content_based import (
    DEFAULT_DECAY_LAMBDA,
    _build_item_document,
    _normalize_tags,
    _parse_timestamp,
    compute_time_decay_weight,
)

REQUIRED_ARTIFACT_FIELDS = ("version", "vector_space_id", "text_config", "vocabulary", "idf")

DEFAULT_SHARED_TEXT_CONFIG: dict[str, Any] = {
    "ngram_range": (1, 2),
    "lowercase": True,
    "strip_accents": "unicode",
    "token_pattern": r"(?u)\b(?:[^\W\d_][\w]*)\b",
    "sublinear_tf": True,
    "max_df": 0.9,
    "min_df": 1,
}


def _normalize_text_config(raw_config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw_config, dict):
        raise ValueError("Artifact field 'text_config' must be a dict.")
    cfg = dict(DEFAULT_SHARED_TEXT_CONFIG)
    cfg.update(raw_config)
    ngram = cfg.get("ngram_range", (1, 2))
    if not isinstance(ngram, (list, tuple)) or len(ngram) != 2:
        raise ValueError("Artifact field 'text_config.ngram_range' must be a 2-element list/tuple.")
    cfg["ngram_range"] = (int(ngram[0]), int(ngram[1]))
    return cfg


class SharedTfidfVectorAdapter:
    """Stateless adapter projecting text/user profiles into an external TF-IDF vector space.

    Preserves scikit-learn's `strip_accents="unicode"` behavior (note: NFKD strips
    combining diacritics while keeping Vietnamese `đ` intact), `ngram_range=(1, 2)`,
    `token_pattern=r"(?u)\\b(?:[^\\W\\d_][\\w]*)\\b"`, `sublinear_tf=True`, and L2 norm.
    """

    def __init__(
        self,
        *,
        version: int,
        vector_space_id: str,
        text_config: dict[str, Any],
        vocabulary: Sequence[str],
        idf: Sequence[float],
    ) -> None:
        if not isinstance(vector_space_id, str) or not vector_space_id.strip():
            raise ValueError("Artifact field 'vector_space_id' must be a non-empty string.")
        if not isinstance(vocabulary, (list, tuple)) or len(vocabulary) == 0:
            raise ValueError("Artifact field 'vocabulary' must be a non-empty list.")
        if not isinstance(idf, (list, tuple)) or len(idf) != len(vocabulary):
            raise ValueError(
                f"Artifact 'vocabulary' ({len(vocabulary)}) and 'idf' ({len(idf) if isinstance(idf, (list, tuple)) else 'invalid'}) must have the same length."
            )

        self.version = int(version)
        self.vector_space_id = vector_space_id.strip()
        self.text_config = _normalize_text_config(text_config)
        self.vocabulary = tuple(str(term) for term in vocabulary)
        self.idf = tuple(float(val) for val in idf)

        self._term_to_idf: dict[str, float] = {}
        for term, idf_val in zip(self.vocabulary, self.idf):
            if term in self._term_to_idf:
                raise ValueError(f"Artifact vocabulary contains duplicate term: '{term}'.")
            if not math.isfinite(idf_val):
                raise ValueError(f"Artifact idf value for term '{term}' must be finite.")
            self._term_to_idf[term] = idf_val

        # Only build the analyzer/preprocessor; weighting uses artifact vocabulary + idf.
        vectorizer = TfidfVectorizer(**self.text_config)
        self._analyzer = vectorizer.build_analyzer()
        self._sublinear_tf = bool(self.text_config.get("sublinear_tf", True))

    @property
    def dim(self) -> int:
        return len(self.vocabulary)

    @classmethod
    def from_artifact_dict(cls, data: dict[str, Any]) -> "SharedTfidfVectorAdapter":
        """Validate and load an adapter from a parsed `item_vector_space.json` dictionary."""
        if not isinstance(data, dict):
            raise ValueError("Vector space artifact payload must be a JSON object/dict.")
        missing = [field for field in REQUIRED_ARTIFACT_FIELDS if field not in data]
        if missing:
            raise ValueError(
                f"Vector space artifact is missing required fields: {', '.join(missing)}."
            )
        return cls(
            version=data["version"],
            vector_space_id=data["vector_space_id"],
            text_config=data["text_config"],
            vocabulary=data["vocabulary"],
            idf=data["idf"],
        )

    @classmethod
    def from_artifact_file(cls, path: Path | str) -> "SharedTfidfVectorAdapter":
        """Load and validate an adapter from a JSON artifact file on disk."""
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Vector space artifact file not found: {file_path}")
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in vector space artifact {file_path}: {exc}") from exc
        return cls.from_artifact_dict(payload)

    def encode_text(self, text: str) -> dict[str, float]:
        """Encode free text into a sparse L2-normalized vector in this artifact's space.

        Returns `{}` when the input text is empty or contains only OOV tokens.
        """
        if not text or not str(text).strip():
            return {}

        tokens = self._analyzer(str(text))
        counts = Counter(tok for tok in tokens if tok in self._term_to_idf)
        if not counts:
            return {}

        raw_weights: dict[str, float] = {}
        for term, count in counts.items():
            tf = (1.0 + math.log(count)) if self._sublinear_tf else float(count)
            weight = tf * self._term_to_idf[term]
            if weight > 0.0 and math.isfinite(weight):
                raw_weights[term] = weight

        if not raw_weights:
            return {}

        norm = math.sqrt(sum(w * w for w in raw_weights.values()))
        if norm <= 0.0 or not math.isfinite(norm):
            return {}

        return {
            term: round(weight / norm, 6)
            for term, weight in sorted(raw_weights.items(), key=lambda pair: (-pair[1], pair[0]))
        }

    def project_user_profile(
        self,
        interactions: Sequence[dict[str, Any]],
        *,
        decay_lambda: float = DEFAULT_DECAY_LAMBDA,
        tag_boost: int = 2,
        max_features: Optional[int] = None,
        positive_only: bool = False,
        reference_time: Optional[datetime] = None,
    ) -> dict[str, float]:
        """Project a user's interaction history into this shared TF-IDF vector space.

        Mathematical convention:
            1. Each interaction `i` gets a signed time-decayed weight:
                   w_i = (score_i - 3.0) * exp(-decay_lambda * days_since_i)
            2. Item text (`item_name + tag_boost * item_tags`) is encoded via `encode_text()`
               into an L2-normalized sparse vector `v_i` in the shared space.
            3. Aggregate vector: `u_raw = sum(w_i * v_i)`.
               - If `positive_only=True`, only positive terms (`u_raw[t] > 0`) are retained
                 for strict compatibility with non-negative cosine/dot-product schemas.
               - By default (`positive_only=False`), returns a signed sparse vector
                 preserving both liked (+) and disliked (-) dimensions.
            4. Final output is L2-normalized (`||u||_2 = 1`) over the retained terms.
        """
        if not interactions:
            return {}

        now_utc = reference_time or datetime.now(timezone.utc)
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)

        accum: dict[str, float] = {}
        for item in interactions:
            score = float(item.get("score", 3.0))
            ts = _parse_timestamp(item.get("timestamp"), fallback=now_utc)
            days_since = max(0.0, (now_utc - ts).total_seconds() / 86400.0)
            w_i = compute_time_decay_weight(score, days_since, decay_lambda)
            if abs(w_i) < 1e-12:
                continue

            item_name = str(item.get("item_name", "")).strip()
            tags = _normalize_tags(item.get("item_tags", []))
            doc = _build_item_document(item_name, tags, tag_boost=tag_boost)
            item_vec = self.encode_text(doc)
            if not item_vec:
                continue

            for term, val in item_vec.items():
                accum[term] = accum.get(term, 0.0) + w_i * val

        if not accum:
            return {}

        filtered = [
            (term, val)
            for term, val in accum.items()
            if (val > 1e-9 if positive_only else abs(val) > 1e-9)
        ]
        if not filtered:
            return {}

        filtered.sort(key=lambda pair: abs(pair[1]), reverse=True)
        if max_features is not None and max_features > 0:
            filtered = filtered[: int(max_features)]

        norm = math.sqrt(sum(val * val for _, val in filtered))
        if norm <= 0.0 or not math.isfinite(norm):
            return {}

        return {
            term: round(val / norm, 6)
            for term, val in filtered
        }
