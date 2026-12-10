from pathlib import Path

from agents import CoordinatorAgent, load_catalog

ROOT = Path(__file__).resolve().parents[1]


def make_coordinator() -> CoordinatorAgent:
    return CoordinatorAgent(load_catalog(ROOT / "data" / "catalog.csv"))


def test_recommend_with_trace_matches_recommend():
    coordinator = make_coordinator()
    recs, metrics = coordinator.recommend(seed_product_id="P001", limit=5)
    recs2, metrics2, trace = coordinator.recommend_with_trace(
        seed_product_id="P001", limit=5
    )
    assert [r.product.product_id for r in recs] == [
        r.product.product_id for r in recs2
    ]
    assert metrics == metrics2
    assert trace.num_candidates == len(coordinator.products) - 1
    assert trace.num_ranked == 5
    assert trace.total_ms >= 0
    assert trace.extra == {}


def test_unknown_preferred_category_does_not_crash_but_flagged():
    coordinator = make_coordinator()
    recs, _, trace = coordinator.recommend_with_trace(
        seed_product_id="P001",
        preferred_category="Khong Ton Tai",
        limit=5,
    )
    assert len(recs) == 5
    assert trace.extra.get("unknown_preferred_category") == "Khong Ton Tai"


def test_limit_larger_than_catalog_returns_all_except_seed():
    coordinator = make_coordinator()
    recs, _, trace = coordinator.recommend_with_trace(
        seed_product_id="P001", limit=len(coordinator.products) + 10
    )
    assert len(recs) == len(coordinator.products) - 1
    assert trace.num_ranked == len(recs)


def test_empty_seed_product_id_is_normalized_to_none():
    coordinator = make_coordinator()
    recs, _, trace = coordinator.recommend_with_trace(
        seed_product_id="", preferences="shampoo", limit=3
    )
    assert len(recs) == 3
    assert trace.num_candidates == len(coordinator.products)

    recs_ws, _, _ = coordinator.recommend_with_trace(
        seed_product_id="   ", preferences="shampoo", limit=3
    )
    assert [r.product.product_id for r in recs_ws] == [
        r.product.product_id for r in recs
    ]


def test_categories_property():
    coordinator = make_coordinator()
    assert coordinator.categories == sorted(
        {product.category for product in coordinator.products}
    )


def test_only_preferred_category_filters_at_retrieval():
    coordinator = make_coordinator()
    target_category = "Skin Care"
    recs, metrics, trace = coordinator.recommend_with_trace(
        seed_product_id="P001",
        preferred_category=target_category,
        limit=5,
        only_preferred_category=True,
    )
    assert len(recs) == 5
    assert all(r.product.category == target_category for r in recs)
    expected_candidates = sum(
        1
        for p in coordinator.products
        if p.product_id != "P001" and p.category == target_category
    )
    assert trace.num_candidates == expected_candidates
    assert metrics.catalog_coverage == len(recs) / len(coordinator.products)


def test_only_preferred_category_with_unknown_category_returns_empty():
    coordinator = make_coordinator()
    recs, metrics, trace = coordinator.recommend_with_trace(
        seed_product_id="P001",
        preferred_category="Khong Ton Tai",
        limit=5,
        only_preferred_category=True,
    )
    assert recs == []
    assert trace.extra.get("unknown_preferred_category") == "Khong Ton Tai"
    assert trace.extra.get("empty_candidates") is True
    assert metrics.catalog_coverage == 0.0
