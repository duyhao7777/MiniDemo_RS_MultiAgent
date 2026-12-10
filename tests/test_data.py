from pathlib import Path

import pytest

from agents import load_catalog, load_interactions, load_users

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def test_load_users_and_interactions_match_catalog():
    products = {p.product_id for p in load_catalog(DATA_DIR / "catalog.csv")}
    users = load_users(DATA_DIR / "users.csv")
    interactions = load_interactions(DATA_DIR / "user_interactions.csv")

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
