from __future__ import annotations

from dataclasses import dataclass

from .catalog_agent import Candidate
from .profile_agent import UserProfile


@dataclass(frozen=True)
class RankedProduct:
    candidate: Candidate
    score: float


class RankingAgent:
    def rank(self, candidates: list[Candidate], profile: UserProfile) -> list[RankedProduct]:
        ranked = []
        for candidate in candidates:
            category_bonus = (
                0.12
                if profile.preferred_category
                and candidate.product.category == profile.preferred_category
                else 0.0
            )
            score = min(1.0, candidate.similarity * 0.88 + category_bonus)
            ranked.append(RankedProduct(candidate=candidate, score=score))
        return sorted(
            ranked,
            key=lambda item: (-item.score, item.candidate.product.product_id),
        )
