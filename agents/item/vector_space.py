"""TF-IDF vector space shared by the item agent and the future user agent.

The item agent owns this encoder: it fits on the catalog, saves a JSON artifact
(vocabulary + idf + config + space id), and exposes stateless `encode(text)` so
another agent can map its own profile text into the exact same vector space.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer

from .schemas import ItemVector, QueryMatches, SimilarItem, SimilarItems

ARTIFACT_VERSION = 1

TEXT_CONFIG: dict[str, Any] = {
    "ngram_range": (1, 2),
    "lowercase": True,
    "strip_accents": "unicode",
    "token_pattern": r"(?u)\b(?:[^\W\d_][\w]*)\b",
    "sublinear_tf": True,
    "max_df": 0.9,
    "min_df": 1,
}

REQUIRED_COLUMNS = (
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
)


@dataclass(frozen=True)
class Product:
    """One catalog row."""

    product_id: str
    title: str
    category: str
    sub_category: str
    brand: str
    description: str
    tags: tuple[str, ...]
    price_vnd: int
    rating: float
    review_count: int

    @property
    def searchable_text(self) -> str:
        """Text indexed for content-based similarity (all informative item fields)."""
        return " ".join(
            [
                self.title,
                self.category,
                self.sub_category,
                self.brand,
                self.description,
                " ".join(self.tags),
            ]
        )


def load_catalog(path: Path) -> list[Product]:
    """Read and validate the item catalog CSV."""
    if not path.is_file():
        raise FileNotFoundError(f"Catalog file not found: {path}")

    products: list[Product] = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        missing = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
        if missing:
            raise ValueError(f"Catalog is missing required columns: {', '.join(missing)}")

        for line_no, row in enumerate(reader, start=2):
            product_id = (row.get("product_id") or "").strip()
            title = (row.get("title") or "").strip()
            category = (row.get("category") or "").strip()
            sub_category = (row.get("sub_category") or "").strip()
            brand = (row.get("brand") or "").strip()
            description = (row.get("description") or "").strip()
            if not product_id or not title or not category or not sub_category or not brand or not description:
                raise ValueError(f"Catalog line {line_no}: missing required text field")

            tags = tuple(tag.strip() for tag in (row.get("tags") or "").split("|") if tag.strip())
            if not tags:
                raise ValueError(f"Catalog line {line_no}: tags must contain at least one tag")
            try:
                price_vnd = int(float(row.get("price_vnd") or 0))
                rating = float(row.get("rating") or 0)
                review_count = int(float(row.get("review_count") or 0))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Catalog line {line_no}: invalid numeric field: {exc}") from exc
            if price_vnd < 0 or not 0 <= rating <= 5 or review_count < 0:
                raise ValueError(f"Catalog line {line_no}: numeric value out of range")

            products.append(
                Product(
                    product_id=product_id,
                    title=title,
                    category=category,
                    sub_category=sub_category,
                    brand=brand,
                    description=description,
                    tags=tags,
                    price_vnd=price_vnd,
                    rating=rating,
                    review_count=review_count,
                )
            )

    if not products:
        raise ValueError("Catalog is empty")
    ids = [product.product_id for product in products]
    if len(set(ids)) != len(ids):
        raise ValueError("Catalog product_id values must be unique")
    return products


def _canonical_config(text_config: dict[str, Any]) -> dict[str, Any]:
    return {**text_config, "ngram_range": list(text_config["ngram_range"])}


def _config_from_artifact(raw: dict[str, Any]) -> dict[str, Any]:
    config = dict(raw)
    ngram_range = config.get("ngram_range")
    if not isinstance(ngram_range, list) or len(ngram_range) != 2:
        raise ValueError("Invalid ngram_range in artifact")
    config["ngram_range"] = (int(ngram_range[0]), int(ngram_range[1]))
    return config


def compute_space_id(
    text_config: dict[str, Any], vocabulary: tuple[str, ...] | list[str], idf: tuple[float, ...] | list[float]
) -> str:
    """Stable id derived from the preprocessing config, vocabulary and idf weights."""
    payload = {
        "version": ARTIFACT_VERSION,
        "text_config": _canonical_config(text_config),
        "vocabulary": list(vocabulary),
        "idf": [round(float(value), 6) for value in idf],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class TfidfVectorSpace:
    """Immutable TF-IDF vector space: stateless transform from artifact vocabulary + idf."""

    def __init__(
        self,
        *,
        vocabulary: list[str] | tuple[str, ...],
        idf: list[float] | tuple[float, ...],
        text_config: dict[str, Any] | None = None,
        source_sha256: str | None = None,
        vector_space_id: str | None = None,
    ) -> None:
        if not vocabulary:
            raise ValueError("Vocabulary must not be empty")
        if len(vocabulary) != len(idf):
            raise ValueError("Vocabulary and idf must have the same length")

        self.text_config = dict(text_config or TEXT_CONFIG)
        self.vocabulary = tuple(str(term) for term in vocabulary)
        self.idf = tuple(float(value) for value in idf)
        self.source_sha256 = source_sha256
        self._index = {term: index for index, term in enumerate(self.vocabulary)}
        if len(self._index) != len(self.vocabulary):
            raise ValueError("Vocabulary contains duplicate terms")

        expected_id = compute_space_id(self.text_config, self.vocabulary, self.idf)
        if vector_space_id is not None and vector_space_id != expected_id:
            raise ValueError("Artifact vector_space_id does not match its contents")
        self.vector_space_id = expected_id

        # Only the analyzer/preprocessor is used; tf-idf weighting is applied by encode().
        vectorizer = TfidfVectorizer(**self.text_config)
        self._analyzer = vectorizer.build_analyzer()
        self._sublinear_tf = bool(self.text_config.get("sublinear_tf", False))

    @property
    def dim(self) -> int:
        return len(self.vocabulary)

    @classmethod
    def fit(cls, texts: list[str], *, source_sha256: str | None = None) -> TfidfVectorSpace:
        """Fit vocabulary and idf on a corpus of item texts."""
        if not texts:
            raise ValueError("Cannot fit a vector space on an empty corpus")
        vectorizer = TfidfVectorizer(**TEXT_CONFIG)
        vectorizer.fit_transform(texts)
        vocabulary = [
            term
            for term, _ in sorted(vectorizer.vocabulary_.items(), key=lambda pair: pair[1])
        ]
        idf = vectorizer.idf_.tolist()
        return cls(
            vocabulary=vocabulary,
            idf=idf,
            text_config=TEXT_CONFIG,
            source_sha256=source_sha256,
        )

    def encode(self, text: str) -> dict[str, float]:
        """Encode arbitrary text into the shared space (sparse L2-normalized TF-IDF)."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        tokens = self._analyzer(text)
        if not tokens:
            return {}

        weights: dict[str, float] = {}
        for term, count in Counter(tokens).items():
            index = self._index.get(term)
            if index is None:
                continue
            tf = 1.0 + math.log(count) if self._sublinear_tf else float(count)
            weight = tf * self.idf[index]
            if weight > 0:
                weights[term] = weight
        if not weights:
            return {}

        norm = math.sqrt(sum(weight * weight for weight in weights.values()))
        return {term: weights[term] / norm for term in sorted(weights)}

    def vector_for(self, product: Product) -> ItemVector:
        """Build the ItemVector for one catalog product."""
        return ItemVector(
            product_id=product.product_id,
            vector_space_id=self.vector_space_id,
            dim=self.dim,
            vector=self.encode(product.searchable_text),
            normalized=True,
        )

    def to_artifact(self) -> dict[str, Any]:
        return {
            "version": ARTIFACT_VERSION,
            "vector_space_id": self.vector_space_id,
            "source_sha256": self.source_sha256,
            "text_config": _canonical_config(self.text_config),
            "vocabulary": list(self.vocabulary),
            "idf": list(self.idf),
        }

    def save(self, path: Path) -> None:
        """Write the artifact atomically so a crash never leaves a partial file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(path.name + ".tmp")
        tmp_path.write_text(json.dumps(self.to_artifact(), ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(path)

    @classmethod
    def load(cls, path: Path) -> TfidfVectorSpace:
        """Load and validate a JSON artifact."""
        if not path.is_file():
            raise FileNotFoundError(f"Vector space artifact not found: {path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read vector space artifact: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError("Vector space artifact must be a JSON object")
        if raw.get("version") != ARTIFACT_VERSION:
            raise ValueError(f"Unsupported vector space artifact version: {raw.get('version')!r}")

        vocabulary = raw.get("vocabulary")
        idf = raw.get("idf")
        text_config = raw.get("text_config")
        if not isinstance(vocabulary, list) or not vocabulary:
            raise ValueError("Artifact vocabulary must be a non-empty list")
        if not isinstance(idf, list) or not all(isinstance(value, (int, float)) for value in idf):
            raise ValueError("Artifact idf must be a list of numbers")
        if not isinstance(text_config, dict):
            raise ValueError("Artifact text_config must be an object")
        try:
            parsed_config = _config_from_artifact(text_config)
            return cls(
                vocabulary=vocabulary,
                idf=idf,
                text_config=parsed_config,
                source_sha256=raw.get("source_sha256"),
                vector_space_id=raw.get("vector_space_id"),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid vector space artifact: {exc}") from exc


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_vector_space(catalog_path: Path, artifact_path: Path) -> TfidfVectorSpace:
    """Load the shared artifact when it matches the catalog; otherwise refit and save it."""
    source_sha256 = file_sha256(catalog_path)

    if artifact_path.is_file():
        try:
            space = TfidfVectorSpace.load(artifact_path)
            same_corpus = space.source_sha256 == source_sha256
            same_config = _canonical_config(space.text_config) == _canonical_config(TEXT_CONFIG)
            if same_corpus and same_config:
                return space
        except (OSError, ValueError):
            pass  # Corrupt or outdated artifact: rebuild it below.

    products = load_catalog(catalog_path)
    space = TfidfVectorSpace.fit(
        [product.searchable_text for product in products],
        source_sha256=source_sha256,
    )
    space.save(artifact_path)
    return space


class ItemIndex:
    """Read-only catalog + vector access used by tools, the task verifier, and callers."""

    def __init__(self, products: list[Product], space: TfidfVectorSpace) -> None:
        if not products:
            raise ValueError("Catalog must contain at least one product")
        self.space = space
        self._products = {product.product_id: product for product in products}
        if len(self._products) != len(products):
            raise ValueError("Catalog product_id values must be unique")
        self._encoded: dict[str, dict[str, float]] = {}

    def _weights(self, product: Product) -> dict[str, float]:
        cached = self._encoded.get(product.product_id)
        if cached is None:
            cached = self.space.encode(product.searchable_text)
            self._encoded[product.product_id] = cached
        return cached

    def __len__(self) -> int:
        return len(self._products)

    def product_ids(self) -> list[str]:
        return list(self._products)

    def get(self, product_id: str) -> Product:
        key = (product_id or "").strip()
        try:
            return self._products[key]
        except KeyError:
            raise ValueError(f"Unknown product_id '{product_id}'") from None

    def list_products(self, limit: int = 20) -> list[dict[str, Any]]:
        return [
            {
                "product_id": product.product_id,
                "title": product.title,
                "category": product.category,
                "sub_category": product.sub_category,
                "brand": product.brand,
            }
            for product in list(self._products.values())[:limit]
        ]

    def vector_for(self, product_id: str) -> ItemVector:
        product = self.get(product_id)
        return ItemVector(
            product_id=product.product_id,
            vector_space_id=self.space.vector_space_id,
            dim=self.space.dim,
            vector=dict(self._weights(product)),
            normalized=True,
        )

    @staticmethod
    def _validate_k(k: int) -> None:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be an integer >= 1")

    @staticmethod
    def _normalize_category(category_filter: str | None) -> str | None:
        if category_filter is not None and not isinstance(category_filter, str):
            raise TypeError("category_filter must be a string or None")
        return (category_filter or "").strip() or None

    @staticmethod
    def _dot(first: dict[str, float], second: dict[str, float]) -> float:
        similarity = sum(
            weight * second.get(term, 0.0) for term, weight in first.items()
        )
        return max(-1.0, min(1.0, similarity))

    @staticmethod
    def _as_similar_item(product: Product, similarity: float) -> SimilarItem:
        return SimilarItem(
            product_id=product.product_id,
            title=product.title,
            category=product.category,
            sub_category=product.sub_category,
            brand=product.brand,
            price_vnd=product.price_vnd,
            rating=product.rating,
            similarity=similarity,
        )

    def find_similar_items(
        self,
        product_id: str,
        k: int = 5,
        category_filter: str | None = None,
    ) -> list[SimilarItem]:
        """Return up to k items most similar to product_id by item-item cosine similarity."""
        self._validate_k(k)
        seed = self.get(product_id)
        seed_weights = self._weights(seed)
        category = self._normalize_category(category_filter)

        scored: list[tuple[float, Product]] = []
        for candidate in self._products.values():
            if candidate.product_id == seed.product_id:
                continue
            if category is not None and candidate.category != category:
                continue
            similarity = self._dot(seed_weights, self._weights(candidate))
            scored.append((similarity, candidate))
        scored.sort(key=lambda pair: (-pair[0], pair[1].product_id))

        return [
            self._as_similar_item(candidate, similarity)
            for similarity, candidate in scored[:k]
        ]

    def search_items(
        self,
        query_text: str,
        k: int = 5,
        category_filter: str | None = None,
    ) -> list[SimilarItem]:
        """Search catalog items by free text using cosine against the encoded query."""
        if not isinstance(query_text, str):
            raise TypeError("query must be a string")
        query = query_text.strip()
        if not query:
            raise ValueError("query must not be empty")
        self._validate_k(k)
        category = self._normalize_category(category_filter)
        query_weights = self.space.encode(query)
        if not query_weights:
            return []

        scored: list[tuple[float, Product]] = []
        for candidate in self._products.values():
            if category is not None and candidate.category != category:
                continue
            similarity = self._dot(query_weights, self._weights(candidate))
            if similarity <= 0:
                continue
            scored.append((similarity, candidate))
        scored.sort(key=lambda pair: (-pair[0], pair[1].product_id))

        return [
            self._as_similar_item(candidate, similarity)
            for similarity, candidate in scored[:k]
        ]

    def similar_payload(
        self,
        product_id: str,
        k: int = 5,
        category_filter: str | None = None,
    ) -> SimilarItems:
        """Structured, verifiable similar-items payload for one seed product."""
        items = self.find_similar_items(product_id, k=k, category_filter=category_filter)
        seed = self.get(product_id)
        return SimilarItems(
            seed_product_id=seed.product_id,
            vector_space_id=self.space.vector_space_id,
            dim=self.space.dim,
            k=k,
            category_filter=self._normalize_category(category_filter),
            items=items,
        )

    def search_payload(
        self,
        query_text: str,
        k: int = 5,
        category_filter: str | None = None,
    ) -> QueryMatches:
        """Structured, verifiable text-query payload for a natural-language search."""
        items = self.search_items(query_text, k=k, category_filter=category_filter)
        return QueryMatches(
            query=query_text.strip(),
            vector_space_id=self.space.vector_space_id,
            dim=self.space.dim,
            k=k,
            category_filter=self._normalize_category(category_filter),
            items=items,
        )


def build_index(catalog_path: Path, artifact_path: Path) -> ItemIndex:
    """Load the catalog and the matching shared vector space."""
    return ItemIndex(load_catalog(catalog_path), ensure_vector_space(catalog_path, artifact_path))
