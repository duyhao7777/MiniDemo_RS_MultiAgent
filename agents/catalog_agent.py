from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer

from .data import Product
from .profile_agent import UserProfile


@dataclass(frozen=True)
class Candidate:
    product: Product
    similarity: float


class CatalogAgent:
    def __init__(self, products: list[Product]) -> None:
        if not products:
            raise ValueError("Catalog must contain at least one product")
        self.products = tuple(products)
        self._index = {product.product_id: index for index, product in enumerate(products)}
        if len(self._index) != len(products):
            raise ValueError("Catalog product_id values must be unique")
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            strip_accents="unicode",
            lowercase=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        self._matrix = self._vectorizer.fit_transform(
            product.searchable_text for product in self.products
        )

    def retrieve(
        self,
        profile: UserProfile,
        category_filter: str | None = None,
    ) -> list[Candidate]:
        query_vector = self._vectorizer.transform([profile.query_text])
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
