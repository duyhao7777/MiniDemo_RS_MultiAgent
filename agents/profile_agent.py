from __future__ import annotations

from dataclasses import dataclass

from .data import Product
from .structured_query import StructuredQuery


@dataclass(frozen=True)
class UserProfile:
    query_text: str
    seed_product_id: str | None
    preferred_category: str | None


class ProfileAgent:
    def build_profile(
        self,
        seed: Product | None,
        preferences: str = "",
        preferred_category: str | None = None,
    ) -> UserProfile:
        preference_text = preferences.strip()
        if seed is None and not preference_text:
            raise ValueError("Choose a seed product or enter a preference query")

        seed_text = seed.searchable_text if seed else ""
        query_text = " ".join(part for part in (seed_text, preference_text) if part)
        return UserProfile(
            query_text=query_text,
            seed_product_id=seed.product_id if seed else None,
            preferred_category=preferred_category,
        )

    def build_profile_for_user(
        self,
        query: StructuredQuery,
        seed: Product | None,
        history_text: str = "",
    ) -> UserProfile:
        """Combine history + current query into one retrieval text."""
        # Fallback: empty history -> use query/seed only.
        # TODO(Hieu): confirm UI shows this ValueError as-is.
        # TODO(Hao): confirm history/keywords/seed order and weights
        # (plain concatenation; weighting needs CatalogAgent support).
        query_text = " ".join(
            part for part in (history_text.strip(), query.keywords.strip()) if part
        )
        if seed is not None and seed.searchable_text not in query_text:
            # TODO(Hao): confirm seed placement/weight.
            query_text = " ".join(
                part for part in (seed.searchable_text, query_text) if part
            )
        if not query_text:
            raise ValueError("Choose a seed product or enter a preference query")
        return UserProfile(
            query_text=query_text,
            seed_product_id=seed.product_id if seed else None,
            preferred_category=query.category,
        )
