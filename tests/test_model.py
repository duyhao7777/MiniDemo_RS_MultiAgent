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
    tokenize,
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


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Sulfate-Free SHAMPOO", ["sulfate", "free", "shampoo"]),
        ("hair-care|nail_polish", ["hair", "care", "nail", "polish"]),
        ("Café crème 2-in-1", ["cafe", "creme", "2", "in", "1"]),
        ("", []),
    ],
)
def test_tokenize_english(raw: str, expected: list[str]) -> None:
    assert tokenize(raw) == expected


def test_default_config_does_not_normalize_vietnamese() -> None:
    """Quyết định #1: luồng gợi ý chỉ tiếng Anh, không bước chuẩn hóa tiếng Việt."""
    assert not hasattr(DEFAULT_CONFIG, "normalize_vietnamese")
    assert DEFAULT_CONFIG.sublinear_tf and DEFAULT_CONFIG.stop_words == "english"


def test_field_weights_change_scores_and_stay_normalized(products) -> None:
    title_only = replace(
        DEFAULT_CONFIG,
        field_weights={"title": 1.0, "category": 0.0, "brand": 0.0, "description": 0.0, "tags": 0.0},
    )
    default_coord = CoordinatorAgent(products, DEFAULT_CONFIG)
    title_coord = CoordinatorAgent(products, title_only)

    default_results, _ = default_coord.recommend(preferences="shower cap", limit=3)
    results, metrics = title_coord.recommend(preferences="shower cap", limit=3)

    assert results[0].product.product_id == "P001"
    assert results[0].similarity != pytest.approx(default_results[0].similarity)
    assert all(0.0 <= r.similarity <= 1.0 + 1e-9 for r in results)
    catalog = title_coord.catalog_agent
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
    boosted_category = next(
        p.category for p in products[1:] if p.category != products[0].category
    )
    config = replace(DEFAULT_CONFIG, similarity_weight=0.5, category_bonus=0.3)
    results, _ = CoordinatorAgent(products, config).recommend(
        seed_product_id=products[0].product_id,
        preferred_category=boosted_category,
        limit=len(products),
    )
    assert any(r.product.category == boosted_category for r in results)
    for result in results:
        bonus = 0.3 if result.product.category == boosted_category else 0.0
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
    """Hồi quy: mô hình mặc định không kém baseline trên split test thật (NDCG@5)."""
    test_queries = [q for q in load_queries() if q["split"] == "test"]
    baseline = evaluate(BASELINE_CONFIG, products, test_queries, k=5)
    default = evaluate(DEFAULT_CONFIG, products, test_queries, k=5)

    assert default["ndcg"] >= baseline["ndcg"]
    assert default["mrr"] >= baseline["mrr"]
