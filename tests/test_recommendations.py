from pathlib import Path

import pytest

from agents import CoordinatorAgent, load_catalog


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def coordinator() -> CoordinatorAgent:
    return CoordinatorAgent(load_catalog(ROOT / "data" / "catalog.csv"))


def test_recommendations_exclude_seed_and_are_ranked(coordinator: CoordinatorAgent) -> None:
    results, _ = coordinator.recommend(seed_product_id="P001", limit=5)

    assert len(results) == 5
    assert all(result.product.product_id != "P001" for result in results)
    assert [result.score for result in results] == sorted(
        (result.score for result in results), reverse=True
    )
    assert all(result.explanation for result in results)


def test_free_text_query_returns_relevant_items(coordinator: CoordinatorAgent) -> None:
    results, metrics = coordinator.recommend(
        preferences="hair shampoo moisturizing",
        limit=3,
    )

    assert results
    assert results[0].product.category == "Hair Care" or "hair" in results[0].product.searchable_text.lower()
    assert 0 < metrics.catalog_coverage <= 1
    assert 0 <= metrics.intra_list_diversity <= 1
    assert 0 <= metrics.mean_relevance <= 1


def test_preferred_category_is_applied_as_a_ranking_boost(
    coordinator: CoordinatorAgent,
) -> None:
    baseline, _ = coordinator.recommend(
        seed_product_id="P001",
        limit=len(coordinator.products),
    )
    boosted, _ = coordinator.recommend(
        seed_product_id="P001",
        preferred_category="Skin Care",
        limit=len(coordinator.products),
    )
    baseline_scores = {item.product.product_id: item.score for item in baseline}
    boosted_scores = {item.product.product_id: item.score for item in boosted}
    skin_care_product_id = next(
        item.product.product_id
        for item in boosted
        if item.product.category == "Skin Care"
    )

    assert boosted_scores[skin_care_product_id] == pytest.approx(
        baseline_scores[skin_care_product_id] + 0.12
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"limit": 0}, "limit must be at least 1"),
        ({"seed_product_id": "missing"}, "Unknown seed product_id"),
        ({}, "Choose a seed product or enter a preference query"),
    ],
)
def test_invalid_requests_fail_explicitly(
    coordinator: CoordinatorAgent,
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        coordinator.recommend(**kwargs)

