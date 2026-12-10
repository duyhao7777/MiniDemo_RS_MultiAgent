"""Điều phối các agent chuyên trách thành một pipeline gợi ý.

Hợp đồng chi tiết xem `docs/agent_contracts.md`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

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


@dataclass(frozen=True)
class RecommendTrace:
    """Thời gian (ms) và số lượng từng stage để debug/sơ đồ luồng."""

    profile_ms: float = 0.0
    retrieval_ms: float = 0.0
    ranking_ms: float = 0.0
    explanation_ms: float = 0.0
    evaluation_ms: float = 0.0
    total_ms: float = 0.0
    num_candidates: int = 0
    num_ranked: int = 0
    extra: dict = field(default_factory=dict)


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

    @property
    def categories(self) -> list[str]:
        """Danh mục hiện có trong catalog (để validate preferred_category)."""
        return sorted({product.category for product in self.products})

    def _normalize_inputs(
        self,
        seed_product_id: str | None,
        preferences: str,
        preferred_category: str | None,
    ) -> tuple[str | None, str, str | None]:
        seed_product_id = (seed_product_id or "").strip() or None
        preferences = (preferences or "").strip()
        if preferred_category is not None:
            preferred_category = preferred_category.strip() or None
        return seed_product_id, preferences, preferred_category

    def recommend(
        self,
        seed_product_id: str | None = None,
        preferences: str = "",
        preferred_category: str | None = None,
        limit: int = 5,
        only_preferred_category: bool = False,
    ) -> tuple[list[Recommendation], EvaluationMetrics]:
        recommendations, metrics, _ = self.recommend_with_trace(
            seed_product_id=seed_product_id,
            preferences=preferences,
            preferred_category=preferred_category,
            limit=limit,
            only_preferred_category=only_preferred_category,
        )
        return recommendations, metrics

    def recommend_with_trace(
        self,
        seed_product_id: str | None = None,
        preferences: str = "",
        preferred_category: str | None = None,
        limit: int = 5,
        only_preferred_category: bool = False,
    ) -> tuple[list[Recommendation], EvaluationMetrics, RecommendTrace]:
        """Chạy full pipeline và trả thêm trace từng stage.

        Giữ nguyên hành vi của `recommend()` để `app.py` và các test cũ
        không bị vỡ. Extra info (category lạ, candidates rỗng) nằm trong
        `trace.extra` thay vì raise thêm lỗi mới.
        """
        total_start = time.perf_counter()
        if limit < 1:
            raise ValueError("limit must be at least 1")

        seed_product_id, preferences, preferred_category = self._normalize_inputs(
            seed_product_id, preferences, preferred_category
        )
        if seed_product_id is not None and seed_product_id not in self._products_by_id:
            raise ValueError(f"Unknown seed product_id: {seed_product_id}")
        extra: dict = {}
        if preferred_category is not None and preferred_category not in self.categories:
            # Không raise để UI/demo không sập; RankingAgent sẽ cho bonus = 0.
            extra["unknown_preferred_category"] = preferred_category

        seed = self._products_by_id.get(seed_product_id) if seed_product_id else None

        start = time.perf_counter()
        profile = self.profile_agent.build_profile(seed, preferences, preferred_category)
        profile_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        category_filter = preferred_category if only_preferred_category else None
        candidates: list[Candidate] = self.catalog_agent.retrieve(
            profile, category_filter=category_filter
        )
        retrieval_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        ranked_all: list[RankedProduct] = self.ranking_agent.rank(candidates, profile)
        ranking_ms = (time.perf_counter() - start) * 1000
        ranked: list[RankedProduct] = ranked_all[:limit]
        if not ranked_all:
            extra["empty_candidates"] = True

        start = time.perf_counter()
        recommendations = [
            Recommendation(
                product=item.candidate.product,
                score=item.score,
                similarity=item.candidate.similarity,
                explanation=self.explanation_agent.explain(
                    item.candidate,
                    seed,
                    profile,
                    query_text=preferences,
                ),
            )
            for item in ranked
        ]
        explanation_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        metrics = self.evaluation_agent.evaluate(ranked, self.catalog_agent)
        evaluation_ms = (time.perf_counter() - start) * 1000

        trace = RecommendTrace(
            profile_ms=profile_ms,
            retrieval_ms=retrieval_ms,
            ranking_ms=ranking_ms,
            explanation_ms=explanation_ms,
            evaluation_ms=evaluation_ms,
            total_ms=(time.perf_counter() - total_start) * 1000,
            num_candidates=len(candidates),
            num_ranked=len(ranked),
            extra=extra,
        )
        return recommendations, metrics, trace
