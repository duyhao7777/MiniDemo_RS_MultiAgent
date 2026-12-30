"""Natural-language text query: deterministic TF-IDF search, filters, payload, and validation."""

from __future__ import annotations

import pytest

from agents.item.vector_space import ItemIndex


def test_search_items_ranks_by_cosine_and_returns_metadata(index: ItemIndex) -> None:
    items = index.search_items("sữa rửa mặt cho da dầu mụn", k=10)

    assert items, "query should match at least the skin-care fixture product"
    assert items[0].product_id == "P001"
    assert all(item.similarity > 0 for item in items)
    assert [item.similarity for item in items] == sorted(
        (item.similarity for item in items), reverse=True
    )

    product = index.get("P001")
    assert items[0].title == product.title
    assert items[0].category == product.category
    assert items[0].sub_category == product.sub_category
    assert items[0].brand == product.brand
    assert items[0].price_vnd == product.price_vnd
    assert items[0].rating == product.rating


def test_search_items_matches_accented_and_unaccented_queries(index: ItemIndex) -> None:
    accented = index.search_items("DẦU GỘI BỒ KẾT", k=3)
    unaccented = index.search_items("dau goi bo ket", k=3)
    lowercase = index.search_items("dầu gội bồ kết", k=3)

    assert accented[0].product_id == "P002"
    assert accented == unaccented == lowercase


def test_search_items_returns_empty_for_oov_query(index: ItemIndex) -> None:
    assert index.search_items("zzzz qqqq xxxx") == []
    payload = index.search_payload("zzzz qqqq xxxx", k=5)
    assert payload.query == "zzzz qqqq xxxx"
    assert payload.items == []


def test_search_items_filter_limit_payload_and_validation(index: ItemIndex) -> None:
    only_one = index.search_items("dầu gội bồ kết", k=1)
    assert len(only_one) == 1
    assert only_one[0].product_id == "P002"
    assert len(index.search_items("dầu gội bồ kết", k=100)) <= 4

    filtered = index.search_items("dầu gội bồ kết", k=5, category_filter="  Hair Care  ")
    assert [item.product_id for item in filtered] == ["P002"]
    assert all(item.category == "Hair Care" for item in filtered)
    assert all(item.category == "Fragrance" for item in index.search_items("nước hoa", category_filter="Fragrance"))

    payload = index.search_payload("  dầu gội bồ kết  ", k=2, category_filter="  Hair Care  ")
    assert payload.query == "dầu gội bồ kết"
    assert payload.vector_space_id == index.space.vector_space_id
    assert payload.dim == index.space.dim
    assert payload.k == 2
    assert payload.category_filter == "Hair Care"
    assert payload.items == index.search_items("dầu gội bồ kết", k=2, category_filter="Hair Care")

    assert index.search_items("dầu gội", k=5, category_filter="Unknown") == []

    with pytest.raises(ValueError, match="query must not be empty"):
        index.search_items("")
    with pytest.raises(ValueError, match="query must not be empty"):
        index.search_items("   \n\t ")
    with pytest.raises(ValueError, match="query must not be empty"):
        index.search_payload("   ")
    with pytest.raises(TypeError, match="query must be a string"):
        index.search_items(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="k"):
        index.search_items("dầu gội", k=0)
    with pytest.raises(ValueError, match="k"):
        index.search_items("dầu gội", k=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="category_filter"):
        index.search_items("dầu gội", category_filter=123)  # type: ignore[arg-type]
