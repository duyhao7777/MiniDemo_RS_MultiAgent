from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .catalog_agent import CatalogAgent
from .ranking_agent import RankedProduct


@dataclass(frozen=True)
class EvaluationMetrics:
    catalog_coverage: float
    intra_list_diversity: float
    mean_relevance: float


SimilarityFn = Callable[[str, str], float]


class EvaluationAgent:
    def evaluate(
        self,
        recommendations: list[RankedProduct],
        catalog_agent: CatalogAgent,
    ) -> EvaluationMetrics:
        """Giữ nguyên signature cũ để `Coordinator`/`app.py` không vỡ.

        Bên trong ủy thác cho `evaluate_with_similarity()` để test/ablation
        có thể truyền hàm similarity giả mà không cần dựng cả CatalogAgent.
        """
        total = len(catalog_agent.products)
        return self.evaluate_with_similarity(
            recommendations,
            similarity_fn=catalog_agent.similarity_between_products
            if hasattr(catalog_agent, "similarity_between_products")
            else catalog_agent.similarity_between,
            total_count=total,
        )

    def evaluate_with_similarity(
        self,
        recommendations: list[RankedProduct],
        similarity_fn: SimilarityFn | Callable[..., float],
        total_count: int,
    ) -> EvaluationMetrics:
        if not recommendations:
            return EvaluationMetrics(0.0, 0.0, 0.0)
        if total_count < 1:
            raise ValueError("total_count must be at least 1")

        products = [item.candidate.product for item in recommendations]
        pairwise: list[float] = []
        for i in range(len(products)):
            for j in range(i + 1, len(products)):
                try:
                    sim = similarity_fn(products[i], products[j])
                except TypeError:
                    # Tương thích hàm nhận product_id: fn(id1, id2)
                    sim = similarity_fn(
                        products[i].product_id, products[j].product_id
                    )
                pairwise.append(float(sim))
        diversity = (
            1.0 - sum(pairwise) / len(pairwise) if pairwise else 0.0
        )
        # Kẹp về [0, 1] vì sai số float có thể cho 1.0000002 / -1e-9.
        diversity = min(1.0, max(0.0, diversity))
        mean_relevance = sum(
            item.candidate.similarity for item in recommendations
        ) / len(recommendations)
        mean_relevance = min(1.0, max(0.0, mean_relevance))
        coverage = min(1.0, len({p.product_id for p in products}) / total_count)
        return EvaluationMetrics(
            catalog_coverage=coverage,
            intra_list_diversity=diversity,
            mean_relevance=mean_relevance,
        )
