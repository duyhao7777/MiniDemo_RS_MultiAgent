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
        seed_product_id="P001", limit=100
    )
    assert len(recs) == len(coordinator.products) - 1
    assert trace.num_ranked == len(recs)


def test_categories_property():
    coordinator = make_coordinator()
    assert "The thao" in coordinator.categories
    assert coordinator.categories == sorted(coordinator.categories)
