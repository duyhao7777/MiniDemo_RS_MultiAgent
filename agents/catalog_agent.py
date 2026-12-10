from __future__ import annotations

import math
from dataclasses import dataclass

from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .data import Product
from .model_config import DEFAULT_CONFIG, RecommenderConfig
from .profile_agent import UserProfile
from .text_processing import normalize_vietnamese


@dataclass(frozen=True)
class Candidate:
    product: Product
    similarity: float


def _field_text(product: Product, field_name: str) -> str:
    if field_name == "tags":
        return " ".join(product.tags)
    return getattr(product, field_name)


class CatalogAgent:
    def __init__(
        self,
        products: list[Product],
        config: RecommenderConfig = DEFAULT_CONFIG,
    ) -> None:
        if not products:
            raise ValueError("Catalog must contain at least one product")
        self.products = tuple(products)
        self.config = config
        self._index = {product.product_id: index for index, product in enumerate(products)}
        if len(self._index) != len(products):
            raise ValueError("Catalog product_id values must be unique")

        if config.field_weights is None:
            # Baseline: một vectorizer trên văn bản ghép của mọi trường.
            self._fields: list[tuple[TfidfVectorizer, float]] = [
                (self._new_vectorizer(), 1.0)
            ]
            texts_per_field = [[product.searchable_text for product in self.products]]
        else:
            # Mỗi trường một vectorizer; nhân sqrt(weight) để tích vô hướng giữa
            # truy vấn và sản phẩm bằng tổng có trọng số của cosine từng trường.
            active = [
                (name, weight) for name, weight in config.field_weights.items() if weight > 0
            ]
            self._fields = [(self._new_vectorizer(), weight) for _, weight in active]
            texts_per_field = [
                [_field_text(product, name) for product in self.products] for name, _ in active
            ]

        blocks = []
        for (vectorizer, weight), texts in zip(self._fields, texts_per_field):
            blocks.append(
                vectorizer.fit_transform([self._prepare(text) for text in texts])
                * math.sqrt(weight)
            )
        self._matrix = normalize(sparse.hstack(blocks).tocsr())

    def _new_vectorizer(self) -> TfidfVectorizer:
        return TfidfVectorizer(
            ngram_range=self.config.ngram_range,
            strip_accents="unicode",
            lowercase=True,
            token_pattern=r"(?u)\b\w+\b",
            sublinear_tf=self.config.sublinear_tf,
            stop_words=self.config.stop_words,
        )

    def _prepare(self, text: str) -> str:
        return normalize_vietnamese(text) if self.config.normalize_vietnamese else text

    def _vectorize_query(self, text: str) -> sparse.csr_matrix:
        prepared = self._prepare(text)
        blocks = [
            vectorizer.transform([prepared]) * math.sqrt(weight)
            for vectorizer, weight in self._fields
        ]
        return normalize(sparse.hstack(blocks).tocsr())

    def retrieve(
        self,
        profile: UserProfile,
        category_filter: str | None = None,
    ) -> list[Candidate]:
        query_vector = self._vectorize_query(profile.query_text)
        scores = (query_vector @ self._matrix.T).toarray().ravel()
        candidates = [
            Candidate(product=product, similarity=float(scores[index]))
            for index, product in enumerate(self.products)
            if product.product_id != profile.seed_product_id
            and (category_filter is None or product.category == category_filter)
        ]
        return candidates

    def similarity_between(self, first: Product, second: Product) -> float:
        first_index = self._index[first.product_id]
        second_index = self._index[second.product_id]
        return float(
            (self._matrix[first_index] @ self._matrix[second_index].T).toarray()[0, 0]
        )
