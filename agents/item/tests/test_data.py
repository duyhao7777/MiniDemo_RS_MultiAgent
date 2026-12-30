"""Sample data: shape, Vietnamese content, and real catalog vectorization."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from agents.item.config import DEFAULT_ARTIFACT_PATH, DEFAULT_CATALOG_PATH
from agents.item.vector_space import (
    TfidfVectorSpace,
    ensure_vector_space,
    file_sha256,
    load_catalog,
)

EXPECTED_CATEGORIES = {
    "Hair Care",
    "Skin Care",
    "Makeup",
    "Personal Care",
    "Nail Care",
    "Fragrance",
}
VIETNAMESE_MARKS = set("ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ")


def test_sample_catalog_has_250_vietnamese_products() -> None:
    products = load_catalog(DEFAULT_CATALOG_PATH)

    assert 200 <= len(products) <= 300
    assert len(products) == 250
    assert len({product.product_id for product in products}) == len(products)
    assert {product.category for product in products} == EXPECTED_CATEGORIES

    for product in products:
        assert product.product_id.startswith("P")
        assert product.title and product.description and product.brand and product.sub_category
        assert product.price_vnd > 0
        assert 0 <= product.rating <= 5
        assert product.review_count > 0
        assert len(product.tags) >= 3
        text = product.title + product.description + "".join(product.tags)
        assert any(char in VIETNAMESE_MARKS for char in text), product.product_id


def test_committed_vector_space_matches_sample_catalog() -> None:
    assert DEFAULT_ARTIFACT_PATH.is_file()
    space = TfidfVectorSpace.load(DEFAULT_ARTIFACT_PATH)

    assert space.source_sha256 == file_sha256(DEFAULT_CATALOG_PATH)
    assert space.dim > 100


def test_real_catalog_vectors_are_non_empty_and_normalized(tmp_path: Path) -> None:
    space = ensure_vector_space(DEFAULT_CATALOG_PATH, tmp_path / "space.json")
    products = load_catalog(DEFAULT_CATALOG_PATH)

    for product in products[:10]:
        vector = space.vector_for(product)
        assert vector.vector_space_id == space.vector_space_id
        assert vector.dim == space.dim
        assert vector.vector
        assert math.sqrt(sum(value * value for value in vector.vector.values())) == pytest.approx(1.0)
