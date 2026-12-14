import sqlite3
from pathlib import Path

import pytest

from agents import (
    DEFAULT_DB_PATH,
    get_user_by_id,
    get_user_interactions,
    import_csv_to_db,
    load_catalog,
    load_interactions,
    load_interactions_from_db,
    load_products_from_db,
    load_users,
    load_users_from_db,
)
from agents.database import get_connection

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def test_load_users_and_interactions_match_catalog():
    catalog = load_catalog(DATA_DIR / "catalog.csv")
    products = {p.product_id for p in catalog}
    users = load_users(DATA_DIR / "users.csv")
    interactions = load_interactions(DATA_DIR / "user_interactions.csv")

    assert len(catalog) == 200
    assert all(p.image_url.startswith(("https://", "http://")) for p in catalog)

    assert len(users) == 52
    user_ids = {u.user_id for u in users}
    assert "U001" in user_ids
    assert all(u.interaction_count >= 2 for u in users)

    assert len(interactions) == 117
    assert all(i.user_id in user_ids for i in interactions)
    assert all(i.product_id in products for i in interactions)


def test_load_users_rejects_missing_columns(tmp_path: Path):
    bad_csv = tmp_path / "users.csv"
    bad_csv.write_text("user_id,preferred_category\nU001,Makeup\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Users CSV must contain columns"):
        load_users(bad_csv)


def test_sqlite_import_is_idempotent_and_matches_csv(tmp_path: Path):
    db_file = tmp_path / "test_demo.db"

    first = import_csv_to_db(db_path=db_file, data_dir=DATA_DIR)
    second = import_csv_to_db(db_path=db_file, data_dir=DATA_DIR)

    assert first == {"products": 200, "users": 52, "user_interactions": 117}
    assert second == first

    db_products = load_products_from_db(db_file)
    db_users = load_users_from_db(db_file)
    db_interactions = load_interactions_from_db(db_file)

    assert len(db_products) == 200
    assert len(db_users) == 52
    assert len(db_interactions) == 117
    assert db_products[0].image_url.startswith("https://")


def test_sqlite_enforces_foreign_keys(tmp_path: Path):
    db_file = tmp_path / "fk_test.db"
    import_csv_to_db(db_path=db_file, data_dir=DATA_DIR)

    with get_connection(db_file) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO user_interactions (user_id, product_id, rating, verified_purchase, timestamp)
                VALUES ('U999', 'P001', 5.0, 1, '2026-01-01');
                """
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO user_interactions (user_id, product_id, rating, verified_purchase, timestamp)
                VALUES ('U001', 'P999', 5.0, 1, '2026-01-01');
                """
            )


def test_sqlite_user_interactions_are_isolated_per_user():
    assert DEFAULT_DB_PATH.exists()
    user = get_user_by_id("U003", db_path=DEFAULT_DB_PATH)
    assert user is not None
    assert user.user_id == "U003"

    all_u003 = get_user_interactions("U003", db_path=DEFAULT_DB_PATH)
    assert len(all_u003) >= 2
    assert all(i.user_id == "U003" for i in all_u003)

    positive_u003 = get_user_interactions(
        "U003", db_path=DEFAULT_DB_PATH, min_rating=4.0
    )
    assert all(i.user_id == "U003" and i.rating >= 4.0 for i in positive_u003)
    assert get_user_interactions("U999", db_path=DEFAULT_DB_PATH) == []
