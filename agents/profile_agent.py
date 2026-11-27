from __future__ import annotations

from dataclasses import dataclass

from .data import Product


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
