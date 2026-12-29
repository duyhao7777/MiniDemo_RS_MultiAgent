"""Standalone offline baseline helpers (sample item loader + stdlib TF-IDF ranker)."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

from domain_specific_agent.knowledge import normalize_text

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_sample_items(path: Path | None = None) -> list[dict[str, Any]]:
    """Load standalone sample items from data/sample_items.json."""
    file_path = path or (DEFAULT_DATA_DIR / "sample_items.json")
    raw = json.loads(file_path.read_text(encoding="utf-8-sig"))
    return list(raw["items"])


def tfidf_baseline_rank(items: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    """Deterministic stdlib TF-IDF + cosine similarity baseline ranker (zero external deps)."""
    docs = [
        normalize_text(
            f"{it.get('title', '')} {it.get('description', '')} {it.get('category', '')} {it.get('product_type', '')}"
        ).split()
        for it in items
    ]
    n_docs = len(docs) or 1
    df: Counter[str] = Counter()
    for tokens in docs:
        for tok in set(tokens):
            df[tok] += 1

    def vec(tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        v = {
            t: (1.0 + math.log(c)) * (math.log((n_docs + 1) / (df.get(t, 0) + 1)) + 1.0)
            for t, c in tf.items()
        }
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    q_vec = vec(normalize_text(query).split())
    scored: list[dict[str, Any]] = []
    for it, tokens in zip(items, docs):
        d_vec = vec(tokens)
        sim = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
        base_score = round(min(0.95, max(0.05, 0.25 + 0.70 * sim)), 5)
        entry = dict(it)
        entry["score"] = base_score
        scored.append(entry)

    scored.sort(key=lambda x: (-x["score"], x["item_id"]))
    return scored
