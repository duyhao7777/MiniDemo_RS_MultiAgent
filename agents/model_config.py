"""Cấu hình mô hình gợi ý content-based.

Mỗi biến thể thí nghiệm là một `RecommenderConfig`, để có thể so sánh trên cùng
tập query/dữ liệu (xem `experiments/run_experiments.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

PRODUCT_FIELDS = ("title", "category", "brand", "description", "tags")


@dataclass(frozen=True)
class RecommenderConfig:
    name: str = "custom"
    # Chuẩn hóa tiếng Việt (bỏ dấu, kể cả đ -> d) cho catalog và truy vấn.
    normalize_vietnamese: bool = False
    # None: ghép mọi trường thành một văn bản (baseline). Ngược lại: mỗi trường có
    # TF-IDF riêng, similarity = tổng có trọng số của cosine từng trường (đã chuẩn hóa).
    field_weights: Mapping[str, float] | None = field(default=None)
    ngram_range: tuple[int, int] = (1, 2)
    sublinear_tf: bool = False
    # Ranking: score = similarity * similarity_weight + category_bonus (nếu khớp).
    similarity_weight: float = 0.88
    category_bonus: float = 0.12

    def __post_init__(self) -> None:
        if self.field_weights is not None:
            unknown = set(self.field_weights) - set(PRODUCT_FIELDS)
            if unknown:
                raise ValueError(f"Unknown product fields: {', '.join(sorted(unknown))}")
            if any(weight < 0 for weight in self.field_weights.values()):
                raise ValueError("Field weights must be non-negative")
            if not any(weight > 0 for weight in self.field_weights.values()):
                raise ValueError("At least one field weight must be positive")
        if self.similarity_weight <= 0 or self.category_bonus < 0:
            raise ValueError("similarity_weight must be > 0 and category_bonus >= 0")


# Mô hình ban đầu của prototype: TF-IDF trên văn bản ghép, strip_accents="unicode".
BASELINE_CONFIG = RecommenderConfig(name="baseline")

# Biến thể được chọn sau thí nghiệm (xem experiments/results.md). Trọng số trường
# được chọn trên tập dev; kết quả báo cáo trên tập test riêng.
DEFAULT_CONFIG = RecommenderConfig(
    name="vi-norm+field-weights",
    normalize_vietnamese=True,
    field_weights={"title": 1.0, "category": 1.0, "brand": 0.5, "description": 2.0, "tags": 2.0},
)
