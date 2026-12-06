from __future__ import annotations

from dataclasses import dataclass

from .catalog_agent import Candidate, CatalogAgent
from .data import Product
from .evaluation_agent import EvaluationAgent, EvaluationMetrics
from .explanation_agent import ExplanationAgent
from .model_config import DEFAULT_CONFIG, RecommenderConfig
from .profile_agent import ProfileAgent
from .ranking_agent import RankedProduct, RankingAgent


@dataclass(frozen=True)
class Recommendation:
    product: Product
    score: float
    similarity: float
    explanation: str


class CoordinatorAgent:
    def __init__(
        self,
        products: list[Product],
        config: RecommenderConfig = DEFAULT_CONFIG,
    ) -> None:
        self.config = config
        self.products = tuple(products)
        self._products_by_id = {product.product_id: product for product in products}
        self.catalog_agent = CatalogAgent(products, config)
        self.profile_agent = ProfileAgent()
        self.ranking_agent = RankingAgent(config)
        self.explanation_agent = ExplanationAgent()
        self.evaluation_agent = EvaluationAgent()

    def recommend(
        self,
        seed_product_id: str | None = None,
        preferences: str = "",
        preferred_category: str | None = None,
        limit: int = 5,
    ) -> tuple[list[Recommendation], EvaluationMetrics]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if seed_product_id is not None and seed_product_id not in self._products_by_id:
            raise ValueError(f"Unknown seed product_id: {seed_product_id}")

        seed = self._products_by_id.get(seed_product_id) if seed_product_id else None
        profile = self.profile_agent.build_profile(seed, preferences, preferred_category)
        candidates: list[Candidate] = self.catalog_agent.retrieve(profile)
        ranked: list[RankedProduct] = self.ranking_agent.rank(candidates, profile)[:limit]
        recommendations = [
            Recommendation(
                product=item.candidate.product,
                score=item.score,
                similarity=item.candidate.similarity,
                explanation=self.explanation_agent.explain(
                    item.candidate, seed, preferences
                ),
            )
            for item in ranked
        ]
        metrics = self.evaluation_agent.evaluate(ranked, self.catalog_agent)
        return recommendations, metrics
