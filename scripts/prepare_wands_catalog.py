"""
Script tai va tien xu ly tap con 200 san pham tu bo du lieu Wayfair WANDS.
Nguon: https://github.com/wayfair/WANDS (MIT License)
Phu trach: Dung (Thanh vien 2 - Data & Catalog)
"""
from __future__ import annotations

import csv
import re
import urllib.request
from pathlib import Path

import pandas as pd

WANDS_PRODUCT_URL = (
    "https://raw.githubusercontent.com/wayfair/WANDS/main/dataset/product.csv"
)
WANDS_LICENSE_URL = (
    "https://raw.githubusercontent.com/wayfair/WANDS/main/LICENSE"
)

TARGET_CATEGORIES = [
    "Furniture",
    "Lighting",
    "Storage & Organization",
    "Kitchen & Tabletop",
    "Outdoor",
]
ITEMS_PER_CATEGORY = 40


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    return slug


def extract_tags_from_wands(
    product_class: str, category_hierarchy: str, features_raw: str
) -> str:
    tags: list[str] = []

    if product_class:
        slug = _slugify(product_class)
        if slug and slug not in tags:
            tags.append(slug)

    for part in category_hierarchy.split("/")[1:]:
        slug = _slugify(part)
        if slug and slug not in tags and len(slug) <= 30:
            tags.append(slug)
        if len(tags) >= 3:
            break

    priority_keys = {
        "dsprimaryproductstyle",
        "color",
        "framematerial",
        "material",
        "primarymaterial",
        "room",
    }
    for feat in str(features_raw).split("|"):
        if ":" not in feat:
            continue
        key, val = feat.split(":", 1)
        key_clean = key.strip().lower()
        val_clean = val.strip().lower()
        if key_clean in priority_keys and val_clean not in {"yes", "no", "none", "other"}:
            slug = _slugify(val_clean)
            if slug and slug not in tags and len(slug) <= 25:
                tags.append(slug)
        if len(tags) >= 6:
            break

    return "|".join(tags[:6]) if tags else "home-goods"


def clean_description(text: str, max_len: int = 320) -> str:
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    if len(cleaned) <= max_len:
        return cleaned
    truncated = cleaned[:max_len].rsplit(" ", 1)[0]
    return f"{truncated}..."


def build_wands_catalog(root: Path) -> None:
    raw_dir = root / "data"
    raw_file = raw_dir / "wands_product_raw.tsv"
    license_file = raw_dir / "WANDS_LICENSE.txt"
    output_file = raw_dir / "catalog.csv"

    if not license_file.exists():
        print("Downloading WANDS MIT LICENSE...")
        urllib.request.urlretrieve(WANDS_LICENSE_URL, license_file)

    if not raw_file.exists():
        print("Downloading WANDS dataset/product.csv...")
        urllib.request.urlretrieve(WANDS_PRODUCT_URL, raw_file)

    df = pd.read_csv(raw_file, sep="\t")
    df = df.dropna(
        subset=[
            "product_name",
            "product_class",
            "category hierarchy",
            "product_description",
            "average_rating",
            "review_count",
        ]
    ).copy()
    df["top_category"] = df["category hierarchy"].apply(
        lambda x: str(x).split("/")[0].strip()
    )

    samples = []
    for cat in TARGET_CATEGORIES:
        cat_df = df[df["top_category"] == cat]
        n = min(len(cat_df), ITEMS_PER_CATEGORY)
        samples.append(cat_df.sample(n=n, random_state=42))

    subset = pd.concat(samples).reset_index(drop=True)

    rows = []
    for idx, item in subset.iterrows():
        hierarchy = str(item["category hierarchy"]).strip()
        parts = [p.strip() for p in hierarchy.split("/") if p.strip()]
        category = parts[0]
        sub_category = parts[1] if len(parts) > 1 else str(item["product_class"]).strip()

        rows.append(
            {
                "product_id": f"P{idx + 1:03d}",
                "title": re.sub(r"\s+", " ", str(item["product_name"]).strip()).title(),
                "category": category,
                "sub_category": sub_category,
                "brand": "Wayfair",
                "description": clean_description(str(item["product_description"])),
                "tags": extract_tags_from_wands(
                    str(item["product_class"]),
                    hierarchy,
                    str(item["product_features"]),
                ),
                "price_vnd": 0,
                "rating": round(float(item["average_rating"]), 2),
                "review_count": int(float(item["review_count"])),
            }
        )

    fieldnames = [
        "product_id",
        "title",
        "category",
        "sub_category",
        "brand",
        "description",
        "tags",
        "price_vnd",
        "rating",
        "review_count",
    ]
    with output_file.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Created {len(rows)} real WANDS products in {output_file}")


if __name__ == "__main__":
    build_wands_catalog(Path(__file__).resolve().parents[1])
