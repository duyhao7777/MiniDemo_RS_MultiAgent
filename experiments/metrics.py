"""Metric xếp hạng offline dùng cho thí nghiệm so sánh mô hình."""

from __future__ import annotations

import math
from typing import Mapping, Sequence


def precision_at_k(ranked_ids: Sequence[str], relevance: Mapping[str, int], k: int) -> float:
    if k < 1:
        raise ValueError("k must be at least 1")
    return sum(1 for item in ranked_ids[:k] if relevance.get(item, 0) > 0) / k


def recall_at_k(ranked_ids: Sequence[str], relevance: Mapping[str, int], k: int) -> float:
    relevant = {item for item, grade in relevance.items() if grade > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked_ids[:k])) / len(relevant)


def ndcg_at_k(ranked_ids: Sequence[str], relevance: Mapping[str, int], k: int) -> float:
    """NDCG với gain 2^rel - 1 (nhãn phân cấp 0/1/2)."""

    def dcg(grades: Sequence[int]) -> float:
        return sum((2**grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(grades))

    actual = dcg([relevance.get(item, 0) for item in ranked_ids[:k]])
    ideal = dcg(sorted(relevance.values(), reverse=True)[:k])
    return actual / ideal if ideal > 0 else 0.0


def reciprocal_rank(ranked_ids: Sequence[str], relevance: Mapping[str, int]) -> float:
    for rank, item in enumerate(ranked_ids, start=1):
        if relevance.get(item, 0) > 0:
            return 1.0 / rank
    return 0.0
