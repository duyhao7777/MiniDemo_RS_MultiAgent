from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Product:
    product_id: str
    title: str
    category: str
    brand: str
    description: str
    tags: tuple[str, ...]
    price_vnd: int
    sub_category: str = ""
    rating: float = 5.0
    review_count: int = 0
    image_url: str = ""

    @property
    def searchable_text(self) -> str:
        parts = [self.title, self.category]
        if self.sub_category:
            parts.append(self.sub_category)
        parts.extend((self.brand, self.description, *self.tags))
        return " ".join(parts)


def load_catalog(path: str | Path) -> list[Product]:
    with Path(path).open(encoding="utf-8-sig", newline="") as catalog_file:
        rows = csv.DictReader(catalog_file)
        required = {
            "product_id",
            "title",
            "category",
            "brand",
            "description",
            "tags",
            "price_vnd",
        }
        if rows.fieldnames is None or not required.issubset(rows.fieldnames):
            raise ValueError(f"Catalog must contain columns: {', '.join(sorted(required))}")

        products = [
            Product(
                product_id=row["product_id"].strip(),
                title=row["title"].strip(),
                category=row["category"].strip(),
                brand=row["brand"].strip(),
                description=row["description"].strip(),
                tags=tuple(tag.strip() for tag in row["tags"].split("|") if tag.strip()),
                price_vnd=int(row["price_vnd"]),
                sub_category=row.get("sub_category", "").strip(),
                rating=float(row.get("rating") or 5.0),
                review_count=int(row.get("review_count") or 0),
                image_url=row.get("image_url", "").strip(),
            )
            for row in rows
        ]

    if not products:
        raise ValueError("Catalog is empty")
    if len({product.product_id for product in products}) != len(products):
        raise ValueError("Catalog product_id values must be unique")
    return products


@dataclass(frozen=True)
class User:
    user_id: str
    source_user_id: str
    interaction_count: int
    avg_rating: float
    preferred_category: str


@dataclass(frozen=True)
class UserInteraction:
    user_id: str
    product_id: str
    rating: float
    verified_purchase: bool
    timestamp: str
    review_title: str = ""


def load_users(path: str | Path) -> list[User]:
    with Path(path).open(encoding="utf-8-sig", newline="") as users_file:
        rows = csv.DictReader(users_file)
        required = {
            "user_id",
            "source_user_id",
            "interaction_count",
            "avg_rating",
            "preferred_category",
        }
        if rows.fieldnames is None or not required.issubset(rows.fieldnames):
            raise ValueError(f"Users CSV must contain columns: {', '.join(sorted(required))}")

        users = [
            User(
                user_id=row["user_id"].strip(),
                source_user_id=row["source_user_id"].strip(),
                interaction_count=int(row["interaction_count"]),
                avg_rating=float(row["avg_rating"]),
                preferred_category=row["preferred_category"].strip(),
            )
            for row in rows
        ]

    if not users:
        raise ValueError("Users file is empty")
    if len({user.user_id for user in users}) != len(users):
        raise ValueError("User user_id values must be unique")
    return users


def load_interactions(path: str | Path) -> list[UserInteraction]:
    with Path(path).open(encoding="utf-8-sig", newline="") as interactions_file:
        rows = csv.DictReader(interactions_file)
        required = {
            "user_id",
            "product_id",
            "rating",
            "verified_purchase",
            "timestamp",
        }
        if rows.fieldnames is None or not required.issubset(rows.fieldnames):
            raise ValueError(
                f"Interactions CSV must contain columns: {', '.join(sorted(required))}"
            )

        interactions = [
            UserInteraction(
                user_id=row["user_id"].strip(),
                product_id=row["product_id"].strip(),
                rating=float(row["rating"]),
                verified_purchase=row["verified_purchase"].strip().lower() == "true",
                timestamp=row["timestamp"].strip(),
                review_title=row.get("review_title", "").strip(),
            )
            for row in rows
        ]

    if not interactions:
        raise ValueError("Interactions file is empty")
    return interactions
