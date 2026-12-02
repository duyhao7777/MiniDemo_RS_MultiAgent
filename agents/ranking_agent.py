from __future__ import annotations

from dataclasses import dataclass

from .catalog_agent import Candidate
from .model_config import DEFAULT_CONFIG, RecommenderConfig
from .profile_agent import UserProfile


@dataclass(frozen=True)
class RankedProduct:
    candidate: Candidate
    score: float


class RankingAgent:
    def __init__(self, config: RecommenderConfig = DEFAULT_CONFIG) -> None:
        self.config = config

    def rank(self, candidates: list[Candidate], profile: UserProfile) -> list[RankedProduct]:
        ranked = []
        for candidate in candidates:
            category_bonus = (
                self.config.category_bonus
                if profile.preferred_category
                and candidate.product.category == profile.preferred_category
                else 0.0
            )
            score = min(1.0, candidate.similarity * self.config.similarity_weight + category_bonus)
            ranked.append(RankedProduct(candidate=candidate, score=score))
        return sorted(
            ranked,
            key=lambda item: (-item.score, item.candidate.product.product_id),
        )
