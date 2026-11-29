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
            )
            for row in rows
        ]

    if not products:
        raise ValueError("Catalog is empty")
    if len({product.product_id for product in products}) != len(products):
        raise ValueError("Catalog product_id values must be unique")
    return products
