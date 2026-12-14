-- Schema SQLite cục bộ cho MiniDemo_RS_MultiAgent
-- Phụ trách: Dũng (Thành viên 2 — Database & Dữ liệu)
-- Quy ước: Giữ ID ẩn danh (P001..P200, U001..U052), không lưu mật khẩu hay PII.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS products (
    product_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    sub_category TEXT NOT NULL DEFAULT '',
    brand TEXT NOT NULL,
    description TEXT NOT NULL,
    tags TEXT NOT NULL,
    price_vnd INTEGER NOT NULL DEFAULT 0 CHECK (price_vnd >= 0),
    rating REAL NOT NULL DEFAULT 5.0 CHECK (rating >= 0.0 AND rating <= 5.0),
    review_count INTEGER NOT NULL DEFAULT 0 CHECK (review_count >= 0),
    image_url TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    source_user_id TEXT NOT NULL,
    interaction_count INTEGER NOT NULL DEFAULT 0 CHECK (interaction_count >= 0),
    avg_rating REAL NOT NULL DEFAULT 0.0 CHECK (avg_rating >= 0.0 AND avg_rating <= 5.0),
    preferred_category TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS user_interactions (
    interaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    product_id TEXT NOT NULL,
    rating REAL NOT NULL CHECK (rating >= 0.0 AND rating <= 5.0),
    verified_purchase INTEGER NOT NULL DEFAULT 0 CHECK (verified_purchase IN (0, 1)),
    timestamp TEXT NOT NULL,
    review_title TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE,
    FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
CREATE INDEX IF NOT EXISTS idx_interactions_user_id ON user_interactions(user_id);
CREATE INDEX IF NOT EXISTS idx_interactions_product_id ON user_interactions(product_id);
CREATE INDEX IF NOT EXISTS idx_interactions_user_rating ON user_interactions(user_id, rating);
