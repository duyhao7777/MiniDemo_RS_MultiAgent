"""Truy vấn và import dữ liệu SQLite cục bộ cho MiniDemo_RS_MultiAgent.

Cung cấp các hàm tạo bảng, import lặp lại được từ CSV và truy vấn tách biệt
theo đúng `user_id` (không rò rỉ lịch sử chéo giữa các user).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from .data import (
    Product,
    User,
    UserInteraction,
    load_catalog,
    load_interactions,
    load_users,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_SCHEMA_PATH = DEFAULT_DATA_DIR / "schema.sql"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "demo.db"


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(Path(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(
    db_path: str | Path = DEFAULT_DB_PATH,
    schema_path: str | Path = DEFAULT_SCHEMA_PATH,
) -> None:
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = Path(schema_path).read_text(encoding="utf-8")
    with get_connection(db_file) as conn:
        conn.executescript(schema_sql)


def import_csv_to_db(
    db_path: str | Path = DEFAULT_DB_PATH,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    schema_path: str | Path = DEFAULT_SCHEMA_PATH,
) -> dict[str, int]:
    """Tạo/làm mới SQLite DB từ 3 file CSV (chạy lặp lại được, idempotent)."""
    data_root = Path(data_dir)
    products = load_catalog(data_root / "catalog.csv")
    users = load_users(data_root / "users.csv")
    interactions = load_interactions(data_root / "user_interactions.csv")

    init_db(db_path=db_path, schema_path=schema_path)

    with get_connection(db_path) as conn:
        # Xóa theo thứ tự bảng con trước bảng cha để tôn trọng khóa ngoại
        conn.execute("DELETE FROM user_interactions;")
        conn.execute("DELETE FROM users;")
        conn.execute("DELETE FROM products;")

        conn.executemany(
            """
            INSERT INTO products (
                product_id, title, category, sub_category, brand,
                description, tags, price_vnd, rating, review_count, image_url
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            [
                (
                    p.product_id,
                    p.title,
                    p.category,
                    p.sub_category,
                    p.brand,
                    p.description,
                    "|".join(p.tags),
                    p.price_vnd,
                    p.rating,
                    p.review_count,
                    p.image_url,
                )
                for p in products
            ],
        )

        conn.executemany(
            """
            INSERT INTO users (
                user_id, source_user_id, interaction_count, avg_rating, preferred_category
            ) VALUES (?, ?, ?, ?, ?);
            """,
            [
                (
                    u.user_id,
                    u.source_user_id,
                    u.interaction_count,
                    u.avg_rating,
                    u.preferred_category,
                )
                for u in users
            ],
        )

        conn.executemany(
            """
            INSERT INTO user_interactions (
                user_id, product_id, rating, verified_purchase, timestamp, review_title
            ) VALUES (?, ?, ?, ?, ?, ?);
            """,
            [
                (
                    i.user_id,
                    i.product_id,
                    i.rating,
                    1 if i.verified_purchase else 0,
                    i.timestamp,
                    i.review_title,
                )
                for i in interactions
            ],
        )

        fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_violations:
            raise ValueError(f"Foreign key violations detected: {len(fk_violations)}")

    return {
        "products": len(products),
        "users": len(users),
        "user_interactions": len(interactions),
    }


def _row_to_product(row: sqlite3.Row) -> Product:
    return Product(
        product_id=row["product_id"],
        title=row["title"],
        category=row["category"],
        brand=row["brand"],
        description=row["description"],
        tags=tuple(tag.strip() for tag in row["tags"].split("|") if tag.strip()),
        price_vnd=int(row["price_vnd"]),
        sub_category=row["sub_category"],
        rating=float(row["rating"]),
        review_count=int(row["review_count"]),
        image_url=row["image_url"],
    )


def _row_to_user(row: sqlite3.Row) -> User:
    return User(
        user_id=row["user_id"],
        source_user_id=row["source_user_id"],
        interaction_count=int(row["interaction_count"]),
        avg_rating=float(row["avg_rating"]),
        preferred_category=row["preferred_category"],
    )


def _row_to_interaction(row: sqlite3.Row) -> UserInteraction:
    return UserInteraction(
        user_id=row["user_id"],
        product_id=row["product_id"],
        rating=float(row["rating"]),
        verified_purchase=bool(row["verified_purchase"]),
        timestamp=row["timestamp"],
        review_title=row["review_title"],
    )


def load_products_from_db(db_path: str | Path = DEFAULT_DB_PATH) -> list[Product]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM products ORDER BY product_id;").fetchall()
    return [_row_to_product(row) for row in rows]


def load_users_from_db(db_path: str | Path = DEFAULT_DB_PATH) -> list[User]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM users ORDER BY user_id;").fetchall()
    return [_row_to_user(row) for row in rows]


def load_interactions_from_db(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[UserInteraction]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM user_interactions ORDER BY user_id, timestamp, interaction_id;"
        ).fetchall()
    return [_row_to_interaction(row) for row in rows]


def get_user_by_id(
    user_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> User | None:
    clean_id = (user_id or "").strip()
    if not clean_id:
        return None
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE user_id = ?;", (clean_id,)
        ).fetchone()
    return _row_to_user(row) if row is not None else None


def get_user_interactions(
    user_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    min_rating: float | None = None,
) -> list[UserInteraction]:
    """Lấy lịch sử tương tác riêng của đúng 1 user (có thể lọc theo min_rating >= 4.0)."""
    clean_id = (user_id or "").strip()
    if not clean_id:
        return []
    with get_connection(db_path) as conn:
        if min_rating is None:
            rows = conn.execute(
                """
                SELECT * FROM user_interactions
                WHERE user_id = ?
                ORDER BY timestamp DESC, interaction_id DESC;
                """,
                (clean_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM user_interactions
                WHERE user_id = ? AND rating >= ?
                ORDER BY timestamp DESC, interaction_id DESC;
                """,
                (clean_id, float(min_rating)),
            ).fetchall()
    return [_row_to_interaction(row) for row in rows]
