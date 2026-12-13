"""Điều phối các agent chuyên trách thành một pipeline gợi ý.

Hợp đồng chi tiết xem `docs/agent_contracts.md`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .catalog_agent import Candidate, CatalogAgent
from .data import Product, UserInteraction
from .evaluation_agent import EvaluationAgent, EvaluationMetrics
from .explanation_agent import ExplanationAgent
from .model_config import DEFAULT_CONFIG, RecommenderConfig
from .profile_agent import ProfileAgent, UserProfile
from .ranking_agent import RankedProduct, RankingAgent
from .structured_query import StructuredQuery
from .user_history import history_profile_text, positive_interactions_for_user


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
        self.explanation_agent = ExplanationAgent(config)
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

    def recommend_for_user(
        self,
        user_id: str,
        query: StructuredQuery,
        interactions: list[UserInteraction] | None = None,
        limit: int = 5,
        only_in_category: bool = False,
    ) -> tuple[list[Recommendation], EvaluationMetrics, RecommendTrace]:
        """Per-user pipeline: history -> profile -> retrieval -> ranking -> explanations.

        Returns (recommendations, metrics, trace); legacy `recommend()` returns
        only (recommendations, metrics).
        """
        # TODO(Dung): load interactions via load_interactions_for_user(user_id) from SQLite.
        # TODO(Hao): confirm this signature and the 3-tuple return.
        # TODO(Hieu/Huy): confirm UI/QA consume the 3-tuple.
        # Step 0: validate input (limit, seed).
        total_start = time.perf_counter()
        if limit < 1:
            raise ValueError("limit must be at least 1")
        # TODO(Hao): confirm unknown seed raises vs flag-only.
        if query.seed_product_id is not None and query.seed_product_id not in self._products_by_id:
            raise ValueError(f"Unknown seed product_id: {query.seed_product_id}")
        extra: dict = {}

        # Step 1: keep only this user's interactions; no cross-user history.
        start = time.perf_counter()
        positives = positive_interactions_for_user(interactions or [], user_id)
        seen_ids = {
            item.product_id
            for item in (interactions or [])
            if item.user_id == user_id
        }
        profile_ms = (time.perf_counter() - start) * 1000

        # Step 2: positive history -> profile text; fallback to query/seed.
        start = time.perf_counter()
        seed = self._products_by_id.get(query.seed_product_id) if query.seed_product_id else None
        history_text = history_profile_text(positives, self._products_by_id)
        if not history_text:
            extra["history_fallback"] = True
        profile: UserProfile = self.profile_agent.build_profile_for_user(
            query, seed, history_text
        )
        profile_ms += (time.perf_counter() - start) * 1000
        if query.category is not None and query.category not in self.categories:
            # Unknown category: no crash, ranking bonus = 0.
            # TODO(Hoang): parser must emit canonical catalog category labels.
            # TODO(Hao): confirm flag-only vs raise.
            extra["unknown_category"] = query.category

        # Step 3: TF-IDF retrieval, exclude seen items, apply hard filters.
        start = time.perf_counter()
        # TODO(Hieu): unknown category + hard filter returns []; UI needs a 0-result state.
        category_filter = query.category if only_in_category else None
        candidates: list[Candidate] = self.catalog_agent.retrieve(
            profile, category_filter=category_filter
        )
        # Exclude products this user already interacted with.
        # TODO(Hao): confirm exclude all seen items vs positives only.
        if seen_ids:
            candidates = [c for c in candidates if c.product.product_id not in seen_ids]
        candidates = self._apply_constraints(candidates, query, extra)
        retrieval_ms = (time.perf_counter() - start) * 1000

        # Step 4: cosine + category bonus; keep top `limit`.
        start = time.perf_counter()
        ranked_all: list[RankedProduct] = self.ranking_agent.rank(candidates, profile)
        ranking_ms = (time.perf_counter() - start) * 1000
        ranked = ranked_all[:limit]
        if not ranked_all:
            extra["empty_candidates"] = True

        # Step 5: English explanations using the same config/tokens.
        start = time.perf_counter()
        recommendations = [
            Recommendation(
                product=item.candidate.product,
                score=item.score,
                similarity=item.candidate.similarity,
                explanation=self.explanation_agent.explain_en(
                    item.candidate, seed, profile, query_text=query.keywords
                ),
            )
            for item in ranked
        ]
        explanation_ms = (time.perf_counter() - start) * 1000

        # Step 6: single-request metrics: coverage, diversity, mean relevance.
        start = time.perf_counter()
        metrics = self.evaluation_agent.evaluate(ranked, self.catalog_agent)
        evaluation_ms = (time.perf_counter() - start) * 1000

        # TODO(Huy/Hieu): freeze trace.extra key names used by tests/UI.
        extra.update({"user_id": user_id, "positive_count": len(positives)})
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

    def _apply_constraints(
        self,
        candidates: list[Candidate],
        query: StructuredQuery,
        extra: dict,
    ) -> list[Candidate]:
        """Post-retrieval hard filters: price range and product type."""
        # TODO(Hoang): constraints must be VND ints matching Product.price_vnd.
        # Price: 0 means unlisted and always passes (unknown price).
        # TODO(Hao): confirm price 0 passes vs is excluded.
        min_price = query.constraints.min_price
        max_price = query.constraints.max_price
        if min_price is not None or max_price is not None:
            kept: list[Candidate] = []
            for candidate in candidates:
                price = candidate.product.price_vnd
                if price == 0:
                    kept.append(candidate)
                    continue
                if min_price is not None and price < min_price:
                    continue
                if max_price is not None and price > max_price:
                    continue
                kept.append(candidate)
            extra["price_filtered"] = len(candidates) - len(kept)
            candidates = kept
        # Product type: substring match on title/tags/sub-category.
        # TODO(Dung/Hoang): add a product_type column and match it exactly.
        # TODO(Hao): approve the schema change.
        if query.product_type:
            needle = query.product_type.casefold()
            kept = [
                candidate
                for candidate in candidates
                if needle
                in " ".join(
                    (
                        candidate.product.title,
                        candidate.product.sub_category,
                        " ".join(candidate.product.tags),
                    )
                ).casefold()
            ]
            extra["product_type_filtered"] = len(candidates) - len(kept)
            candidates = kept
        return candidates
