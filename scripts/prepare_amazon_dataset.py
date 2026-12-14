"""
Script stream va tien xu ly tap con du lieu thuc te tu Amazon Reviews 2023 (All_Beauty).
Nguon: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
Muc dich su dung: Nghien cuu hoc thuat (Academic / Research).
Phu trach: Dung (Thanh vien 2 - Data & Catalog)
"""
from __future__ import annotations

import csv
import datetime
import json
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

META_URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/meta_categories/meta_All_Beauty.jsonl"
)
REVIEW_URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/"
    "resolve/main/raw/review_categories/All_Beauty.jsonl"
)

MAX_REVIEW_LINES = 200_000
MAX_PRODUCTS = 200
MAX_CANDIDATE_ASINS = 1_000
MIN_INTERACTIONS_PER_USER = 2
USD_TO_VND = 25_000


def _clean_text(text: str, max_len: int = 320) -> str:
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[:max_len].rsplit(" ", 1)[0] + "..."


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")


def _match_category_text(text: str) -> str | None:
    if any(k in text for k in ("nail polish", "nail lacquer", "manicure", "pedicure", "cuticle", "nail")):
        return "Nail Care"
    if any(k in text for k in ("lipstick", "mascara", "eyeliner", "eyeshadow", "foundation", "makeup", "lip gloss", "blush", "concealer", "eyebrow")):
        return "Makeup"
    if any(k in text for k in ("shampoo", "conditioner", "hairspray", "detangler", "hairbrush", "hair brush", "hair", "scalp", "wig", "comb")):
        return "Hair Care"
    if any(k in text for k in ("perfume", "cologne", "fragrance", "eau de", "scent")):
        return "Fragrance"
    if any(k in text for k in ("skin", "cream", "serum", "lotion", "moisturizer", "cleanser", "face", "facial", "acne", "sunscreen")):
        return "Skin Care"
    return None


def _infer_category(title: str, description: str, features: list[str]) -> str:
    # Ưu tiên khớp trên title trước để tránh mô tả dài chứa từ khóa phụ gây nhầm ngành hàng.
    title_match = _match_category_text(title.lower())
    if title_match is not None:
        return title_match
    combined = f"{title} {description} {' '.join(features)}".lower()
    return _match_category_text(combined) or "Personal Care"


def _is_clean_beauty_item(title: str, description: str) -> bool:
    if sum(c.isascii() and c.isalpha() for c in description) < 15:
        return False
    title_lower = title.lower()
    combined = f"{title} {description}".lower()
    food_terms = ("seasoning", "cajun", "candy", "snack", "tea bag", "bag box", "coffee deluxe")
    beauty_terms = ("skin", "hair", "face", "nail", "makeup", "cream", "lotion", "serum", "shampoo", "soap", "shave", "scrub", "lip")
    if any(term in title_lower for term in food_terms) and not any(b in combined for b in beauty_terms):
        return False
    return True


def _extract_image_url(images: object) -> str:
    if not isinstance(images, list):
        return ""
    ordered = sorted(
        (item for item in images if isinstance(item, dict)),
        key=lambda item: 0 if str(item.get("variant") or "").upper() == "MAIN" else 1,
    )
    for item in ordered:
        for key in ("large", "hi_res", "thumb"):
            url = str(item.get(key) or "").strip()
            if url.startswith(("https://", "http://")):
                return url
    return ""


def _extract_tags(category: str, brand: str, title: str, features: list[str]) -> str:
    tags: list[str] = [_slugify(category)]
    brand_slug = _slugify(brand)
    if brand_slug and brand_slug not in tags and len(brand_slug) <= 25:
        tags.append(brand_slug)

    keywords = [
        "organic", "natural", "moisturizing", "hydrating", "waterproof",
        "anti-aging", "vitamin-c", "sulfate-free", "paraben-free", "vegan",
        "hair", "skin", "face", "nail", "makeup", "serum", "shampoo",
        "cream", "oil", "brush", "scent", "travel",
    ]
    combined = f"{title} {' '.join(features)}".lower()
    for kw in keywords:
        if kw.replace("-", " ") in combined and kw not in tags:
            tags.append(kw)
        if len(tags) >= 6:
            break
    return "|".join(tags[:6])


def build_amazon_dataset(root: Path) -> None:
    data_dir = root / "data"

    # 1. Stream reviews to find active users with multiple verified purchases
    print(f"Streaming up to {MAX_REVIEW_LINES} reviews from All_Beauty.jsonl...")
    user_reviews: dict[str, list[dict]] = defaultdict(list)
    with urllib.request.urlopen(REVIEW_URL) as resp:
        for i, raw_line in enumerate(resp):
            if i >= MAX_REVIEW_LINES:
                break
            rec = json.loads(raw_line.decode("utf-8"))
            uid = str(rec.get("user_id") or "").strip()
            asin = str(rec.get("parent_asin") or "").strip()
            if not uid or not asin or not rec.get("verified_purchase"):
                continue
            user_reviews[uid].append(rec)

    # Keep users with >= 3 distinct products to maximize overlap with clean metadata
    active_users: dict[str, list[dict]] = {}
    target_asins: set[str] = set()
    for uid, recs in user_reviews.items():
        by_asin: dict[str, dict] = {}
        for r in recs:
            by_asin[r["parent_asin"]] = r
        if len(by_asin) >= 3:
            active_users[uid] = list(by_asin.values())
            target_asins.update(by_asin.keys())
            if len(target_asins) >= MAX_CANDIDATE_ASINS:
                break

    print(
        f"Collected {len(active_users)} active users and {len(target_asins)} candidate ASINs."
    )

    # 2. Stream metadata for candidate ASINs
    print("Streaming metadata from meta_All_Beauty.jsonl...")
    meta_by_asin: dict[str, dict] = {}
    with urllib.request.urlopen(META_URL) as resp:
        for raw_line in resp:
            rec = json.loads(raw_line.decode("utf-8"))
            asin = str(rec.get("parent_asin") or "").strip()
            if asin not in target_asins:
                continue
            title = str(rec.get("title") or "").strip()
            desc_list = [str(d).strip() for d in (rec.get("description") or []) if str(d).strip()]
            feat_list = [str(f).strip() for f in (rec.get("features") or []) if str(f).strip()]
            full_desc = " ".join(desc_list) if desc_list else " ".join(feat_list)
            if not title or not full_desc or not _is_clean_beauty_item(title, full_desc):
                continue
            meta_by_asin[asin] = rec
            if len(meta_by_asin) >= MAX_PRODUCTS:
                break

    print(f"Matched {len(meta_by_asin)} clean products with descriptions/features.")

    # 3. Build catalog.csv (P001..P200)
    asin_to_pid: dict[str, str] = {}
    pid_to_cat: dict[str, str] = {}
    catalog_rows: list[dict] = []

    for idx, (asin, meta) in enumerate(meta_by_asin.items(), start=1):
        pid = f"P{idx:03d}"
        asin_to_pid[asin] = pid

        title = _clean_text(meta["title"], max_len=140)
        desc_parts = [str(d).strip() for d in (meta.get("description") or []) if str(d).strip()]
        feat_parts = [str(f).strip() for f in (meta.get("features") or []) if str(f).strip()]
        full_desc = " ".join(desc_parts) if desc_parts else " ".join(feat_parts)
        description = _clean_text(full_desc, max_len=320)

        brand = str(meta.get("store") or "Amazon Beauty").strip()
        category = _infer_category(title, description, feat_parts)
        pid_to_cat[pid] = category

        raw_price = meta.get("price")
        try:
            price_vnd = int(round(float(raw_price) * USD_TO_VND)) if raw_price else 0
        except (TypeError, ValueError):
            price_vnd = 0

        rating = round(float(meta.get("average_rating") or 4.5), 2)
        review_count = int(meta.get("rating_number") or 0)

        catalog_rows.append(
            {
                "product_id": pid,
                "title": title,
                "category": category,
                "sub_category": str(meta.get("main_category") or "All Beauty").strip(),
                "brand": brand,
                "description": description,
                "tags": _extract_tags(category, brand, title, feat_parts),
                "price_vnd": price_vnd,
                "rating": rating,
                "review_count": review_count,
                "image_url": _extract_image_url(meta.get("images")),
            }
        )

    # 4. Build users.csv and user_interactions.csv for users with >= 2 interactions in catalog
    user_rows: list[dict] = []
    interaction_rows: list[dict] = []
    user_idx = 1

    for src_uid, recs in active_users.items():
        valid_recs = [r for r in recs if r["parent_asin"] in asin_to_pid]
        if len(valid_recs) < MIN_INTERACTIONS_PER_USER:
            continue

        uid = f"U{user_idx:03d}"
        user_idx += 1

        cats = []
        ratings = []
        for r in valid_recs:
            pid = asin_to_pid[r["parent_asin"]]
            cats.append(pid_to_cat[pid])
            rating_val = float(r.get("rating") or 5.0)
            ratings.append(rating_val)

            ts_ms = int(r.get("timestamp") or 0)
            date_str = (
                datetime.datetime.fromtimestamp(
                    ts_ms / 1000, tz=datetime.timezone.utc
                ).strftime("%Y-%m-%d")
                if ts_ms > 0
                else ""
            )

            interaction_rows.append(
                {
                    "user_id": uid,
                    "product_id": pid,
                    "rating": rating_val,
                    "verified_purchase": str(bool(r.get("verified_purchase"))),
                    "timestamp": date_str,
                    "review_title": _clean_text(r.get("title") or "", max_len=100),
                }
            )

        top_cat = Counter(cats).most_common(1)[0][0]
        user_rows.append(
            {
                "user_id": uid,
                "source_user_id": src_uid,
                "interaction_count": len(valid_recs),
                "avg_rating": round(sum(ratings) / len(ratings), 2),
                "preferred_category": top_cat,
            }
        )

    # Sort interactions oldest first per user (chronological train/test split)
    interaction_rows.sort(key=lambda x: (x["user_id"], x["timestamp"]), reverse=False)

    # Write CSV files
    catalog_path = data_dir / "catalog.csv"
    with catalog_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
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
                "image_url",
            ],
        )
        writer.writeheader()
        writer.writerows(catalog_rows)

    users_path = data_dir / "users.csv"
    with users_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "user_id",
                "source_user_id",
                "interaction_count",
                "avg_rating",
                "preferred_category",
            ],
        )
        writer.writeheader()
        writer.writerows(user_rows)

    interactions_path = data_dir / "user_interactions.csv"
    with interactions_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "user_id",
                "product_id",
                "rating",
                "verified_purchase",
                "timestamp",
                "review_title",
            ],
        )
        writer.writeheader()
        writer.writerows(interaction_rows)

    print(
        f"Done! Saved {len(catalog_rows)} products, {len(user_rows)} users, "
        f"and {len(interaction_rows)} interactions."
    )


if __name__ == "__main__":
    build_amazon_dataset(Path(__file__).resolve().parents[1])
