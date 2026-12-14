"""Per-user Coordinator tests (Cuong): no leak, fallback, English output."""

from pathlib import Path

from agents import CoordinatorAgent, StructuredQuery, load_catalog, load_interactions

ROOT = Path(__file__).resolve().parents[1]

# TODO(Dung/Huy): use fixtures/DB once the SQLite loader lands.
# TODO(Huy): cover price/product_type filters, unknown category,
# only_in_category, and limit validation.
# TODO(Huy): assert another user's history text never enters this profile.


def make_coordinator() -> CoordinatorAgent:
    return CoordinatorAgent(load_catalog(ROOT / "data" / "catalog.csv"))


def test_no_cross_user_leak():
    # Same query, two users -> isolated histories, no items from own history.
    coordinator = make_coordinator()
    interactions = load_interactions(ROOT / "data" / "user_interactions.csv")
    query = StructuredQuery(keywords="moisturizing cream")
    recs_a, _, trace_a = coordinator.recommend_for_user(
        "U001", query, interactions, limit=5
    )
    recs_b, _, trace_b = coordinator.recommend_for_user(
        "U002", query, interactions, limit=5
    )
    assert recs_a and recs_b
    # Each user's own seen items are excluded from their own list.
    own_a = {i.product_id for i in interactions if i.user_id == "U001"}
    own_b = {i.product_id for i in interactions if i.user_id == "U002"}
    assert all(r.product.product_id not in own_a for r in recs_a)
    assert all(r.product.product_id not in own_b for r in recs_b)
    # Different histories -> different rankings for the same query.
    assert trace_a.extra["positive_count"] != trace_b.extra["positive_count"] or [
        r.product.product_id for r in recs_a
    ] != [r.product.product_id for r in recs_b]


def test_fallback_without_positive_history():
    # User with no rating >= 4.0 -> fallback to query/seed still returns results.
    coordinator = make_coordinator()
    query = StructuredQuery(keywords="shampoo for dry hair")
    recs, _, trace = coordinator.recommend_for_user("UNKNOWN_USER", query, [], limit=5)
    assert len(recs) == 5
    assert trace.extra["positive_count"] == 0
    assert trace.extra.get("history_fallback") is True


def test_explanations_are_english():
    # New contract: UI fully English, no Vietnamese diacritics in output.
    coordinator = make_coordinator()
    query = StructuredQuery(keywords="cream", seed_product_id="P001")
    recs, _, _ = coordinator.recommend_for_user("U001", query, [], limit=3)
    assert all(r.explanation.endswith(".") for r in recs)
    assert all(r.explanation.isascii() for r in recs)
