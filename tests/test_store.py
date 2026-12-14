from pathlib import Path

import pytest

from agents import get_user_interactions, import_csv_to_db, load_products_from_db
from agents.store import (
    authenticate_account,
    ensure_store_ready,
    get_cart,
    get_product_reviews,
    get_search_history,
    get_user_orders,
    mark_order_delivered,
    merge_guest_cart,
    place_order,
    record_search,
    register_account,
    set_cart_item,
    submit_product_review,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def make_test_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "store_test.db"
    ensure_store_ready(db_path=db_file, data_dir=DATA_DIR)
    return db_file


def test_register_and_authenticate_account(tmp_path: Path):
    db_file = make_test_db(tmp_path)
    user, account = register_account(
        username="alex_demo",
        password="secret123",
        display_name="Alex Demo",
        preferred_category="Skin Care",
        db_path=db_file,
    )
    assert user.user_id.startswith("U")
    assert user.preferred_category == "Skin Care"
    assert account.username == "alex_demo"

    authed = authenticate_account("alex_demo", "secret123", db_path=db_file)
    assert authed is not None
    assert authed[0].user_id == user.user_id

    assert authenticate_account("alex_demo", "wrongpass", db_path=db_file) is None
    with pytest.raises(ValueError, match="already taken"):
        register_account("alex_demo", "secret123", "Alex 2", db_path=db_file)


def test_cart_merge_order_delivery_and_review_flow(tmp_path: Path):
    db_file = make_test_db(tmp_path)
    products = {p.product_id: p for p in load_products_from_db(db_file)}
    target_product = products["P001"]
    old_reviews = target_product.review_count

    user, _ = register_account(
        username="shopper01",
        password="pass1234",
        display_name="Shopper One",
        db_path=db_file,
    )

    merged = merge_guest_cart(user.user_id, {"P001": 2, "P002": 1}, db_path=db_file)
    assert merged == {"P001": 2, "P002": 1}

    updated = set_cart_item(user.user_id, "P002", 0, db_path=db_file)
    assert updated == {"P001": 2}

    order = place_order(
        user_id=user.user_id,
        items=[(target_product, 2)],
        receiver_name="Shopper One",
        phone="0901234567",
        shipping_address="123 Demo Street",
        payment_method="Cash on Delivery (COD)",
        db_path=db_file,
    )
    assert order.status == "Confirmed"
    assert order.total_vnd == target_product.price_vnd * 2
    assert get_cart(user.user_id, db_path=db_file) == {}

    mark_order_delivered(order.order_id, user.user_id, db_path=db_file)
    orders = get_user_orders(user.user_id, db_path=db_file)
    assert len(orders) == 1
    assert orders[0].status == "Delivered"

    review = submit_product_review(
        user_id=user.user_id,
        product_id="P001",
        rating=5.0,
        review_title="Great shower cap",
        comment="Fits well and keeps hair completely dry.",
        order_id=order.order_id,
        db_path=db_file,
    )
    assert review.verified_purchase is True

    reviews = get_product_reviews("P001", db_path=db_file)
    assert any(r.interaction_id == review.interaction_id and r.comment for r in reviews)

    interactions = get_user_interactions(user.user_id, db_path=db_file, min_rating=4.0)
    assert len(interactions) == 1
    assert interactions[0].product_id == "P001"

    refreshed_products = {p.product_id: p for p in load_products_from_db(db_file)}
    assert refreshed_products["P001"].review_count == old_reviews + 1


def test_search_history_and_csv_reimport_cascade(tmp_path: Path):
    db_file = make_test_db(tmp_path)
    record_search("U001", "moisturizing shampoo", category_filter="Hair Care", db_path=db_file)
    history = get_search_history("U001", db_path=db_file)
    assert len(history) == 1
    assert history[0].query_text == "moisturizing shampoo"

    # Re-importing CSVs must still succeed with store tables present.
    counts = import_csv_to_db(db_path=db_file, data_dir=DATA_DIR)
    assert counts["products"] == 200
