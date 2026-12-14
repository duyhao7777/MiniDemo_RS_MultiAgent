"""SQLite persistence for e-commerce storefront flows (accounts, cart, orders, reviews, search history).

Extends the core `products`, `users`, and `user_interactions` tables defined in
`data/schema.sql` without breaking `import_csv_to_db()` idempotency.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .data import Product, User
from .database import (
    DEFAULT_DATA_DIR,
    DEFAULT_DB_PATH,
    _row_to_user,
    get_connection,
    import_csv_to_db,
)

STORE_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS store_accounts (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS cart_items (
    user_id TEXT NOT NULL,
    product_id TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, product_id),
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE,
    FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    receiver_name TEXT NOT NULL,
    phone TEXT NOT NULL,
    shipping_address TEXT NOT NULL,
    payment_method TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    total_vnd INTEGER NOT NULL CHECK (total_vnd >= 0),
    status TEXT NOT NULL DEFAULT 'Confirmed',
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS order_items (
    order_item_id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    product_id TEXT NOT NULL,
    product_title TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_vnd INTEGER NOT NULL CHECK (unit_price_vnd >= 0),
    FOREIGN KEY (order_id) REFERENCES orders(order_id) ON DELETE CASCADE,
    FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS search_history (
    search_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    query_text TEXT NOT NULL,
    seed_product_id TEXT NOT NULL DEFAULT '',
    category_filter TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS review_comments (
    interaction_id INTEGER PRIMARY KEY,
    comment TEXT NOT NULL DEFAULT '',
    order_id TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (interaction_id) REFERENCES user_interactions(interaction_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_orders_user_id ON orders(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_search_history_user_id ON search_history(user_id, search_id DESC);
"""

_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")


@dataclass(frozen=True)
class StoreAccount:
    user_id: str
    username: str
    display_name: str
    created_at: str


@dataclass(frozen=True)
class OrderItem:
    product_id: str
    product_title: str
    quantity: int
    unit_price_vnd: int


@dataclass(frozen=True)
class Order:
    order_id: str
    user_id: str
    receiver_name: str
    phone: str
    shipping_address: str
    payment_method: str
    note: str
    total_vnd: int
    status: str
    created_at: str
    items: tuple[OrderItem, ...]


@dataclass(frozen=True)
class SearchHistoryEntry:
    search_id: int
    user_id: str
    query_text: str
    seed_product_id: str
    category_filter: str
    created_at: str


@dataclass(frozen=True)
class ProductReview:
    interaction_id: int
    user_id: str
    author_name: str
    product_id: str
    rating: float
    verified_purchase: bool
    timestamp: str
    review_title: str
    comment: str


def _utc_now_date() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _hash_password(password: str, salt_hex: str | None = None) -> str:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
    return f"{salt.hex()}:{digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    if ":" not in stored_hash:
        return False
    salt_hex, expected_hex = stored_hash.split(":", 1)
    candidate = _hash_password(password, salt_hex=salt_hex)
    return hmac.compare_digest(candidate, f"{salt_hex}:{expected_hex}")


def init_store_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    with get_connection(db_file) as conn:
        conn.executescript(STORE_SCHEMA_SQL)


def ensure_store_ready(
    db_path: str | Path = DEFAULT_DB_PATH,
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> None:
    """Ensure core CSV tables and e-commerce store tables exist in SQLite."""
    db_file = Path(db_path)
    needs_import = not db_file.exists()
    if not needs_import:
        with get_connection(db_file) as conn:
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='products';"
            ).fetchone()
            if row is None:
                needs_import = True
            else:
                count_row = conn.execute("SELECT COUNT(*) AS cnt FROM products;").fetchone()
                needs_import = count_row is None or int(count_row["cnt"]) == 0
    if needs_import:
        import_csv_to_db(db_path=db_file, data_dir=data_dir)
    init_store_db(db_file)


def _next_user_id(conn: sqlite3.Connection) -> str:
    rows = conn.execute("SELECT user_id FROM users;").fetchall()
    max_num = 0
    for row in rows:
        match = re.fullmatch(r"U(\d+)", row["user_id"])
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"U{max_num + 1:03d}"


def register_account(
    username: str,
    password: str,
    display_name: str,
    preferred_category: str = "",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> tuple[User, StoreAccount]:
    clean_username = (username or "").strip().lower()
    clean_name = (display_name or "").strip()
    if not _USERNAME_RE.match(clean_username):
        raise ValueError(
            "Username must be 3-32 characters (letters, numbers, '.', '_', or '-')."
        )
    if len(password or "") < 4:
        raise ValueError("Password must be at least 4 characters.")
    if not clean_name:
        raise ValueError("Please enter a display name.")

    created_at = _utc_now_iso()
    password_hash = _hash_password(password)

    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT 1 FROM store_accounts WHERE username = ?;",
            (clean_username,),
        ).fetchone()
        if existing is not None:
            raise ValueError(f"Username '{clean_username}' is already taken.")

        user_id = _next_user_id(conn)
        conn.execute(
            """
            INSERT INTO users (
                user_id, source_user_id, interaction_count, avg_rating, preferred_category
            ) VALUES (?, ?, 0, 0.0, ?);
            """,
            (user_id, f"WEB_{clean_username}", preferred_category.strip()),
        )
        conn.execute(
            """
            INSERT INTO store_accounts (
                user_id, username, display_name, password_hash, created_at
            ) VALUES (?, ?, ?, ?, ?);
            """,
            (user_id, clean_username, clean_name, password_hash, created_at),
        )
        user_row = conn.execute(
            "SELECT * FROM users WHERE user_id = ?;", (user_id,)
        ).fetchone()
        account_row = conn.execute(
            "SELECT * FROM store_accounts WHERE user_id = ?;", (user_id,)
        ).fetchone()

    assert user_row is not None and account_row is not None
    return _row_to_user(user_row), StoreAccount(
        user_id=account_row["user_id"],
        username=account_row["username"],
        display_name=account_row["display_name"],
        created_at=account_row["created_at"],
    )


def authenticate_account(
    username: str,
    password: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> tuple[User, StoreAccount] | None:
    clean_username = (username or "").strip().lower()
    if not clean_username or not password:
        return None
    with get_connection(db_path) as conn:
        account_row = conn.execute(
            "SELECT * FROM store_accounts WHERE username = ?;",
            (clean_username,),
        ).fetchone()
        if account_row is None or not _verify_password(password, account_row["password_hash"]):
            return None
        user_row = conn.execute(
            "SELECT * FROM users WHERE user_id = ?;",
            (account_row["user_id"],),
        ).fetchone()
    if user_row is None:
        return None
    return _row_to_user(user_row), StoreAccount(
        user_id=account_row["user_id"],
        username=account_row["username"],
        display_name=account_row["display_name"],
        created_at=account_row["created_at"],
    )


def get_account_by_user_id(
    user_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> StoreAccount | None:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM store_accounts WHERE user_id = ?;",
            ((user_id or "").strip(),),
        ).fetchone()
    if row is None:
        return None
    return StoreAccount(
        user_id=row["user_id"],
        username=row["username"],
        display_name=row["display_name"],
        created_at=row["created_at"],
    )


def get_cart(user_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, int]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT product_id, quantity FROM cart_items WHERE user_id = ? ORDER BY updated_at, product_id;",
            (user_id,),
        ).fetchall()
    return {row["product_id"]: int(row["quantity"]) for row in rows}


def set_cart_item(
    user_id: str,
    product_id: str,
    quantity: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        if quantity <= 0:
            conn.execute(
                "DELETE FROM cart_items WHERE user_id = ? AND product_id = ?;",
                (user_id, product_id),
            )
        else:
            conn.execute(
                """
                INSERT INTO cart_items (user_id, product_id, quantity, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, product_id) DO UPDATE SET
                    quantity = excluded.quantity,
                    updated_at = excluded.updated_at;
                """,
                (user_id, product_id, int(quantity), now),
            )
    return get_cart(user_id, db_path=db_path)


def merge_guest_cart(
    user_id: str,
    guest_cart: dict[str, int],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    if not guest_cart:
        return get_cart(user_id, db_path=db_path)
    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        valid_ids = {
            row["product_id"]
            for row in conn.execute("SELECT product_id FROM products;").fetchall()
        }
        for product_id, qty in guest_cart.items():
            if product_id not in valid_ids or int(qty) <= 0:
                continue
            conn.execute(
                """
                INSERT INTO cart_items (user_id, product_id, quantity, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, product_id) DO UPDATE SET
                    quantity = cart_items.quantity + excluded.quantity,
                    updated_at = excluded.updated_at;
                """,
                (user_id, product_id, int(qty), now),
            )
    return get_cart(user_id, db_path=db_path)


def clear_cart(user_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM cart_items WHERE user_id = ?;", (user_id,))


def place_order(
    user_id: str,
    items: list[tuple[Product, int]],
    receiver_name: str,
    phone: str,
    shipping_address: str,
    payment_method: str,
    note: str = "",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> Order:
    clean_receiver = (receiver_name or "").strip()
    clean_phone = (phone or "").strip()
    clean_address = (shipping_address or "").strip()
    clean_payment = (payment_method or "").strip() or "Cash on Delivery (COD)"
    clean_note = (note or "").strip()

    valid_items = [(p, int(qty)) for p, qty in items if int(qty) > 0]
    if not valid_items:
        raise ValueError("Your shopping bag is empty.")
    if not clean_receiver:
        raise ValueError("Please enter the recipient's full name.")
    if not clean_phone:
        raise ValueError("Please enter a contact phone number.")
    if not clean_address:
        raise ValueError("Please enter a shipping address.")

    total_vnd = sum(product.price_vnd * qty for product, qty in valid_items)
    created_at = _utc_now_iso()
    order_id = f"ORD-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{secrets.token_hex(2).upper()}"

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO orders (
                order_id, user_id, receiver_name, phone, shipping_address,
                payment_method, note, total_vnd, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Confirmed', ?);
            """,
            (
                order_id,
                user_id,
                clean_receiver,
                clean_phone,
                clean_address,
                clean_payment,
                clean_note,
                total_vnd,
                created_at,
            ),
        )
        conn.executemany(
            """
            INSERT INTO order_items (
                order_id, product_id, product_title, quantity, unit_price_vnd
            ) VALUES (?, ?, ?, ?, ?);
            """,
            [
                (order_id, product.product_id, product.title, qty, product.price_vnd)
                for product, qty in valid_items
            ],
        )
        conn.execute("DELETE FROM cart_items WHERE user_id = ?;", (user_id,))

    return Order(
        order_id=order_id,
        user_id=user_id,
        receiver_name=clean_receiver,
        phone=clean_phone,
        shipping_address=clean_address,
        payment_method=clean_payment,
        note=clean_note,
        total_vnd=total_vnd,
        status="Confirmed",
        created_at=created_at,
        items=tuple(
            OrderItem(
                product_id=product.product_id,
                product_title=product.title,
                quantity=qty,
                unit_price_vnd=product.price_vnd,
            )
            for product, qty in valid_items
        ),
    )


def get_user_orders(
    user_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[Order]:
    with get_connection(db_path) as conn:
        order_rows = conn.execute(
            "SELECT * FROM orders WHERE user_id = ? ORDER BY created_at DESC, order_id DESC;",
            (user_id,),
        ).fetchall()
        if not order_rows:
            return []
        order_ids = [row["order_id"] for row in order_rows]
        placeholders = ",".join("?" for _ in order_ids)
        item_rows = conn.execute(
            f"SELECT * FROM order_items WHERE order_id IN ({placeholders}) ORDER BY order_item_id;",
            order_ids,
        ).fetchall()

    items_by_order: dict[str, list[OrderItem]] = {oid: [] for oid in order_ids}
    for row in item_rows:
        items_by_order[row["order_id"]].append(
            OrderItem(
                product_id=row["product_id"],
                product_title=row["product_title"],
                quantity=int(row["quantity"]),
                unit_price_vnd=int(row["unit_price_vnd"]),
            )
        )

    return [
        Order(
            order_id=row["order_id"],
            user_id=row["user_id"],
            receiver_name=row["receiver_name"],
            phone=row["phone"],
            shipping_address=row["shipping_address"],
            payment_method=row["payment_method"],
            note=row["note"],
            total_vnd=int(row["total_vnd"]),
            status=row["status"],
            created_at=row["created_at"],
            items=tuple(items_by_order.get(row["order_id"], ())),
        )
        for row in order_rows
    ]


def mark_order_delivered(
    order_id: str,
    user_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE orders SET status = 'Delivered' WHERE order_id = ? AND user_id = ?;",
            (order_id, user_id),
        )


def record_search(
    user_id: str,
    query_text: str,
    seed_product_id: str = "",
    category_filter: str = "",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    clean_query = (query_text or "").strip()
    clean_seed = (seed_product_id or "").strip()
    if not clean_query and not clean_seed:
        return
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO search_history (
                user_id, query_text, seed_product_id, category_filter, created_at
            ) VALUES (?, ?, ?, ?, ?);
            """,
            (user_id, clean_query, clean_seed, (category_filter or "").strip(), _utc_now_iso()),
        )


def get_search_history(
    user_id: str,
    limit: int = 10,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[SearchHistoryEntry]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM search_history
            WHERE user_id = ?
            ORDER BY search_id DESC
            LIMIT ?;
            """,
            (user_id, int(limit)),
        ).fetchall()
    return [
        SearchHistoryEntry(
            search_id=int(row["search_id"]),
            user_id=row["user_id"],
            query_text=row["query_text"],
            seed_product_id=row["seed_product_id"],
            category_filter=row["category_filter"],
            created_at=row["created_at"],
        )
        for row in rows
    ]


def submit_product_review(
    user_id: str,
    product_id: str,
    rating: float,
    review_title: str,
    comment: str = "",
    order_id: str = "",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> ProductReview:
    rating_val = float(rating)
    if not (1.0 <= rating_val <= 5.0):
        raise ValueError("Rating must be between 1 and 5 stars.")
    clean_title = (review_title or "").strip()
    clean_comment = (comment or "").strip()
    if not clean_title and not clean_comment:
        raise ValueError("Please enter a review headline or comment.")
    if not clean_title:
        clean_title = clean_comment[:80]

    today = _utc_now_date()
    with get_connection(db_path) as conn:
        prod_row = conn.execute(
            "SELECT rating, review_count FROM products WHERE product_id = ?;",
            (product_id,),
        ).fetchone()
        if prod_row is None:
            raise ValueError(f"Unknown product_id: {product_id}")

        cursor = conn.execute(
            """
            INSERT INTO user_interactions (
                user_id, product_id, rating, verified_purchase, timestamp, review_title
            ) VALUES (?, ?, ?, 1, ?, ?);
            """,
            (user_id, product_id, rating_val, today, clean_title),
        )
        interaction_id = int(cursor.lastrowid)
        if clean_comment or order_id:
            conn.execute(
                """
                INSERT INTO review_comments (interaction_id, comment, order_id)
                VALUES (?, ?, ?);
                """,
                (interaction_id, clean_comment, order_id),
            )

        old_rating = float(prod_row["rating"])
        old_count = int(prod_row["review_count"])
        new_count = old_count + 1
        new_rating = round((old_rating * old_count + rating_val) / new_count, 2)
        conn.execute(
            "UPDATE products SET rating = ?, review_count = ? WHERE product_id = ?;",
            (new_rating, new_count, product_id),
        )

        stats_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt, COALESCE(AVG(rating), 0.0) AS avg_r
            FROM user_interactions
            WHERE user_id = ?;
            """,
            (user_id,),
        ).fetchone()
        top_cat_row = conn.execute(
            """
            SELECT p.category, COUNT(*) AS cnt
            FROM user_interactions ui
            JOIN products p ON p.product_id = ui.product_id
            WHERE ui.user_id = ?
            GROUP BY p.category
            ORDER BY cnt DESC
            LIMIT 1;
            """,
            (user_id,),
        ).fetchone()
        if stats_row is not None:
            conn.execute(
                """
                UPDATE users
                SET interaction_count = ?,
                    avg_rating = ?,
                    preferred_category = CASE
                        WHEN ? != '' THEN ?
                        ELSE preferred_category
                    END
                WHERE user_id = ?;
                """,
                (
                    int(stats_row["cnt"]),
                    round(float(stats_row["avg_r"]), 2),
                    top_cat_row["category"] if top_cat_row else "",
                    top_cat_row["category"] if top_cat_row else "",
                    user_id,
                ),
            )

        acc_row = conn.execute(
            "SELECT display_name FROM store_accounts WHERE user_id = ?;",
            (user_id,),
        ).fetchone()
        author_name = acc_row["display_name"] if acc_row else user_id

    return ProductReview(
        interaction_id=interaction_id,
        user_id=user_id,
        author_name=author_name,
        product_id=product_id,
        rating=rating_val,
        verified_purchase=True,
        timestamp=today,
        review_title=clean_title,
        comment=clean_comment,
    )


def get_product_reviews(
    product_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[ProductReview]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                ui.interaction_id,
                ui.user_id,
                COALESCE(sa.display_name, ui.user_id) AS author_name,
                ui.product_id,
                ui.rating,
                ui.verified_purchase,
                ui.timestamp,
                ui.review_title,
                COALESCE(rc.comment, '') AS comment
            FROM user_interactions ui
            LEFT JOIN store_accounts sa ON sa.user_id = ui.user_id
            LEFT JOIN review_comments rc ON rc.interaction_id = ui.interaction_id
            WHERE ui.product_id = ?
            ORDER BY ui.timestamp DESC, ui.interaction_id DESC;
            """,
            (product_id,),
        ).fetchall()
    return [
        ProductReview(
            interaction_id=int(row["interaction_id"]),
            user_id=row["user_id"],
            author_name=row["author_name"],
            product_id=row["product_id"],
            rating=float(row["rating"]),
            verified_purchase=bool(row["verified_purchase"]),
            timestamp=row["timestamp"],
            review_title=row["review_title"],
            comment=row["comment"],
        )
        for row in rows
    ]


def get_reviewed_product_ids_for_user(
    user_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> set[str]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT DISTINCT product_id FROM user_interactions WHERE user_id = ?;",
            (user_id,),
        ).fetchall()
    return {row["product_id"] for row in rows}
