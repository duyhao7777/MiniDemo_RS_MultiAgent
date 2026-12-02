from dataclasses import replace
from pathlib import Path

import pytest

from agents import (
    BASELINE_CONFIG,
    DEFAULT_CONFIG,
    CoordinatorAgent,
    RecommenderConfig,
    load_catalog,
    normalize_vietnamese,
)
from experiments.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from experiments.run_experiments import evaluate, load_queries

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def products():
    return load_catalog(ROOT / "data" / "catalog.csv")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Điện thoại", "dien thoai"),
        ("ĐỒNG HỒ thông minh", "dong ho thong minh"),
        ("tai-nghe|khong_day", "tai nghe khong day"),
        ("  Chăm sóc   da!  ", "cham soc da"),
        ("dien thoai", "dien thoai"),
    ],
)
def test_normalize_vietnamese(raw: str, expected: str) -> None:
    assert normalize_vietnamese(raw) == expected


def test_accented_query_matches_unaccented_catalog(products) -> None:
    coordinator = CoordinatorAgent(products, DEFAULT_CONFIG)
    accented, _ = coordinator.recommend(preferences="điện thoại", limit=2)
    plain, _ = coordinator.recommend(preferences="dien thoai", limit=2)

    assert [r.product.product_id for r in accented] == [r.product.product_id for r in plain]
    assert {r.product.category for r in accented} == {"Dien tu"}
    assert accented[0].similarity == pytest.approx(plain[0].similarity)


def test_baseline_misses_d_with_stroke(products) -> None:
    """Ghi lại lỗi của baseline: strip_accents không đổi 'đ' thành 'd'."""
    baseline = CoordinatorAgent(products, BASELINE_CONFIG)
    accented, _ = baseline.recommend(preferences="điện thoại", limit=1)
    plain, _ = baseline.recommend(preferences="dien thoai", limit=1)

    assert accented[0].similarity < plain[0].similarity


def test_field_weights_change_scores_and_stay_normalized(products) -> None:
    title_only = replace(
        DEFAULT_CONFIG,
        field_weights={"title": 1.0, "category": 0.0, "brand": 0.0, "description": 0.0, "tags": 0.0},
    )
    coordinator = CoordinatorAgent(products, title_only)
    results, metrics = coordinator.recommend(preferences="loa bluetooth", limit=3)

    assert results[0].product.product_id == "P003"
    assert all(0.0 <= r.similarity <= 1.0 + 1e-9 for r in results)
    catalog = coordinator.catalog_agent
    assert catalog.similarity_between(products[0], products[0]) == pytest.approx(1.0)
    assert 0 <= metrics.intra_list_diversity <= 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"field_weights": {"price": 1.0}},
        {"field_weights": {"title": -1.0}},
        {"field_weights": {"title": 0.0}},
        {"similarity_weight": 0.0},
    ],
)
def test_invalid_config_fails_explicitly(kwargs) -> None:
    with pytest.raises(ValueError):
        RecommenderConfig(**kwargs)


def test_ranking_uses_configured_weights(products) -> None:
    config = replace(DEFAULT_CONFIG, similarity_weight=0.5, category_bonus=0.3)
    results, _ = CoordinatorAgent(products, config).recommend(
        seed_product_id="P001", preferred_category="The thao", limit=len(products)
    )
    for result in results:
        bonus = 0.3 if result.product.category == "The thao" else 0.0
        assert result.score == pytest.approx(min(1.0, result.similarity * 0.5 + bonus))


def test_ranking_metrics() -> None:
    relevance = {"a": 2, "b": 1}
    assert precision_at_k(["a", "x", "b"], relevance, 3) == pytest.approx(2 / 3)
    assert recall_at_k(["x", "a"], relevance, 2) == pytest.approx(0.5)
    assert ndcg_at_k(["a", "b"], relevance, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "a"], relevance, 2) < 1.0
    assert ndcg_at_k(["x", "y"], relevance, 2) == 0.0
    assert reciprocal_rank(["x", "b"], relevance) == pytest.approx(0.5)


def test_default_model_does_not_regress_on_test_queries(products) -> None:
    """Hồi quy: mô hình mặc định không kém baseline trên split test (NDCG@5)."""
    test_queries = [q for q in load_queries() if q["split"] == "test"]
    baseline = evaluate(BASELINE_CONFIG, products, test_queries, k=5)
    default = evaluate(DEFAULT_CONFIG, products, test_queries, k=5)

    assert default["ndcg"] >= baseline["ndcg"]
    assert default["mrr"] >= baseline["mrr"]
