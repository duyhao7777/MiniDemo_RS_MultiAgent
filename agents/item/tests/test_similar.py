"""Item-item similarity: deterministic cosine ranking, validation, and edge cases."""

from __future__ import annotations

import pytest

from agents.item.schemas import SimilarItem
from agents.item.vector_space import ItemIndex, Product, TfidfVectorSpace


def _dot(index: ItemIndex, seed_id: str, other_id: str) -> float:
    seed = index.vector_for(seed_id).vector
    other = index.vector_for(other_id).vector
    return sum(weight * other.get(term, 0.0) for term, weight in seed.items())


def test_find_similar_items_ranks_other_items_by_cosine(index: ItemIndex) -> None:
    seed_id = "P001"
    items = index.find_similar_items(seed_id, k=10)

    assert len(items) == 3
    assert all(item.product_id != seed_id for item in items)

    expected_order = sorted(
        ["P002", "P003", "P004"],
        key=lambda pid: (-_dot(index, seed_id, pid), pid),
    )
    assert [item.product_id for item in items] == expected_order
    for position, item in enumerate(items):
        assert item.similarity == pytest.approx(_dot(index, seed_id, item.product_id), abs=1e-12)
        assert 0.0 <= item.similarity <= 1.0
        if position:
            assert items[position - 1].similarity >= item.similarity

    other = index.get(items[0].product_id)
    assert items[0].title == other.title
    assert items[0].category == other.category
    assert items[0].sub_category == other.sub_category
    assert items[0].brand == other.brand
    assert items[0].price_vnd == other.price_vnd
    assert items[0].rating == other.rating


def test_find_similar_items_k_filter_and_validation(index: ItemIndex) -> None:
    assert len(index.find_similar_items("P001", k=1)) == 1
    assert len(index.find_similar_items("P001", k=99)) == 3

    with pytest.raises(ValueError, match="k"):
        index.find_similar_items("P001", k=0)
    with pytest.raises(ValueError, match="k"):
        index.find_similar_items("P001", k=-1)
    with pytest.raises(ValueError, match="k"):
        index.find_similar_items("P001", k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="k"):
        index.find_similar_items("P001", k=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown product_id"):
        index.find_similar_items("P999")
    with pytest.raises(ValueError, match="Unknown product_id"):
        index.find_similar_items("   ")

    filtered = index.find_similar_items("P001", k=5, category_filter="Hair Care")
    assert [item.product_id for item in filtered] == ["P002"]
    assert index.find_similar_items("P001", category_filter="  Hair Care  ") == filtered
    assert index.find_similar_items("P001", category_filter="Unknown Category") == []

    payload = index.similar_payload("P001", k=2, category_filter="  Hair Care  ")
    assert payload.seed_product_id == "P001"
    assert payload.vector_space_id == index.space.vector_space_id
    assert payload.dim == index.space.dim
    assert payload.k == 2
    assert payload.category_filter == "Hair Care"
    assert payload.items == filtered


def test_similar_items_payload_without_filter_matches_direct_list(index: ItemIndex) -> None:
    payload = index.similar_payload("P001", k=2)

    assert payload.k == 2
    assert payload.category_filter is None
    assert payload.items == index.find_similar_items("P001", k=2)
    assert all(isinstance(item, SimilarItem) for item in payload.items)


def test_similar_items_tie_break_is_deterministic() -> None:
    def product(pid: str, title: str, description: str) -> Product:
        return Product(
            product_id=pid,
            title=title,
            category="Test",
            sub_category="Test",
            brand="Brand",
            description=description,
            tags=("test",),
            price_vnd=1000,
            rating=4.0,
            review_count=1,
        )

    products = [
        product("P004", "gamma delta", "gamma delta"),
        product("P003", "alpha beta", "alpha beta"),
        product("P001", "alpha beta", "alpha beta"),
        product("P002", "alpha beta", "alpha beta"),
    ]
    # Fit with the same searchable-text composition as the index would see.
    space = TfidfVectorSpace.fit([p.searchable_text for p in products])
    index = ItemIndex(products, space)

    items = index.find_similar_items("P001", k=3)

    assert [item.product_id for item in items[:2]] == ["P002", "P003"]
    assert items[0].similarity == pytest.approx(items[1].similarity, abs=1e-12)


def test_vector_for_returns_isolated_dict_copy(index: ItemIndex) -> None:
    first = index.vector_for("P001")
    original = dict(first.vector)
    first.vector.pop(next(iter(first.vector)))

    again = index.vector_for("P001")
    assert again.vector == original
