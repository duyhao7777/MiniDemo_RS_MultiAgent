from dataclasses import replace
from pathlib import Path

import pytest

from agents import (
    BASELINE_CONFIG,
    DEFAULT_CONFIG,
    CoordinatorAgent,
    Product,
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


@pytest.fixture(scope="module")
def vietnamese_products():
    return [
        Product(
            product_id="VN01",
            title="Dien thoai chup anh dem",
            category="Dien tu",
            brand="VPhone",
            description="Dien thoai thong minh camera sac net pin ben bi",
            tags=("dien-thoai", "chup-anh", "pin-trau"),
            price_vnd=8500000,
        ),
        Product(
            product_id="VN02",
            title="Dien thoai pho thong 5G",
            category="Dien tu",
            brand="VPhone",
            description="Dien thoai man hinh lon nghe goi ro rang",
            tags=("dien-thoai", "5g"),
            price_vnd=4500000,
        ),
        Product(
            product_id="VN03",
            title="Tai nghe bluetooth chong on",
            category="Dien tu",
            brand="SoundVN",
            description="Tai nghe khong day am thanh trong treo",
            tags=("tai-nghe", "bluetooth"),
            price_vnd=1200000,
        ),
        Product(
            product_id="VN04",
            title="Dong ho theo doi suc khoe",
            category="The thao",
            brand="FitVN",
            description="Dong ho thong minh do nhip tim chay bo",
            tags=("dong-ho", "suc-khoe", "the-thao"),
            price_vnd=2100000,
        ),
        Product(
            product_id="VN05",
            title="Tham tap yoga chong truot",
            category="The thao",
            brand="FitVN",
            description="Tham tap yoga tai nha em ai ben dep",
            tags=("yoga", "the-thao"),
            price_vnd=350000,
        ),
    ]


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


def test_accented_query_matches_unaccented_catalog(vietnamese_products) -> None:
    coordinator = CoordinatorAgent(vietnamese_products, DEFAULT_CONFIG)
    accented, _ = coordinator.recommend(preferences="điện thoại", limit=2)
    plain, _ = coordinator.recommend(preferences="dien thoai", limit=2)

    assert [r.product.product_id for r in accented] == [r.product.product_id for r in plain]
    assert {r.product.category for r in accented} == {"Dien tu"}
    assert accented[0].similarity == pytest.approx(plain[0].similarity)


def test_baseline_misses_d_with_stroke(vietnamese_products) -> None:
    """Ghi lại lỗi của baseline: strip_accents không đổi 'đ' thành 'd'."""
    baseline = CoordinatorAgent(vietnamese_products, BASELINE_CONFIG)
    accented, _ = baseline.recommend(preferences="điện thoại", limit=1)
    plain, _ = baseline.recommend(preferences="dien thoai", limit=1)

    assert accented[0].similarity < plain[0].similarity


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


def test_default_model_does_not_regress_on_vietnamese_queries(vietnamese_products) -> None:
    """Hồi quy: mô hình mặc định không kém baseline trên bộ query tiếng Việt mẫu."""
    vn_queries = [
        {"id": "q1", "preferences": "điện thoại chụp ảnh", "relevance": {"VN01": 2, "VN02": 1}},
        {"id": "q2", "preferences": "đồng hồ theo dõi sức khỏe", "relevance": {"VN04": 2}},
        {"id": "q3", "preferences": "tai nghe bluetooth", "relevance": {"VN03": 2}},
        {"id": "q4", "preferences": "tập yoga tại nhà", "relevance": {"VN05": 2, "VN04": 1}},
    ]
    baseline = evaluate(BASELINE_CONFIG, vietnamese_products, vn_queries, k=3)
    default = evaluate(DEFAULT_CONFIG, vietnamese_products, vn_queries, k=3)

    assert default["ndcg"] >= baseline["ndcg"]
    assert default["mrr"] >= baseline["mrr"]
