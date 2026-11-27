from __future__ import annotations

from dataclasses import dataclass

from .catalog_agent import CatalogAgent
from .ranking_agent import RankedProduct


@dataclass(frozen=True)
class EvaluationMetrics:
    catalog_coverage: float
    intra_list_diversity: float
    mean_relevance: float


class EvaluationAgent:
    def evaluate(
        self,
        recommendations: list[RankedProduct],
        catalog_agent: CatalogAgent,
    ) -> EvaluationMetrics:
        if not recommendations:
            return EvaluationMetrics(0.0, 0.0, 0.0)

        products = [item.candidate.product for item in recommendations]
        pairwise_similarities = [
            catalog_agent.similarity_between(products[i], products[j])
            for i in range(len(products))
            for j in range(i + 1, len(products))
        ]
        diversity = (
            1.0 - sum(pairwise_similarities) / len(pairwise_similarities)
            if pairwise_similarities
            else 0.0
        )
        return EvaluationMetrics(
            catalog_coverage=len({product.product_id for product in products})
            / len(catalog_agent.products),
            intra_list_diversity=diversity,
            mean_relevance=sum(item.candidate.similarity for item in recommendations)
            / len(recommendations),
        )
