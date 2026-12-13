"""Per-user history helpers (content-based only, no cross-user data)."""

from __future__ import annotations

from .data import Product, UserInteraction

# Positive signal cutoff agreed in README decisions.
# TODO(Huy): re-evaluate 4.0 on real data.
POSITIVE_RATING_THRESHOLD = 4.0


def positive_interactions_for_user(
    interactions: list[UserInteraction],
    user_id: str,
) -> list[UserInteraction]:
    """Filter to one user's positive interactions only."""
    return [
        item
        for item in interactions
        if item.user_id == user_id and item.rating >= POSITIVE_RATING_THRESHOLD
    ]


def history_profile_text(
    positives: list[UserInteraction],
    products_by_id: dict[str, Product],
    max_items: int = 5,
) -> str:
    """Build profile text from positive history; empty if no history."""
    # Concatenate searchable_text of up to max_items positives.
    # TODO(Huy): confirm recency (needs timestamp sort), dedupe, and
    # whether verified_purchase is required.
    # TODO(Dung): DB foreign keys should prevent missing products (skipped here).
    # TODO(Hao): confirm searchable_text vs titles+tags, and max_items.
    parts: list[str] = []
    for item in positives[:max_items]:
        product = products_by_id.get(item.product_id)
        if product is not None:
            parts.append(product.searchable_text)
    return " ".join(parts)
