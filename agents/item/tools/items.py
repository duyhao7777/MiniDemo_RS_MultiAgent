"""Function calling tools: catalog lookup and deterministic item vector computation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, tool

from ..vector_space import ItemIndex
from .sandbox import Sandbox

VECTOR_DIR = "vectors"
SIMILAR_DIR = "similar"
SEARCH_DIR = "search"


def vector_output_path(product_id: str) -> str:
    return f"{VECTOR_DIR}/{product_id}.json"


def similar_output_path(product_id: str) -> str:
    return f"{SIMILAR_DIR}/{product_id}.json"


def normalize_filter(category_filter: str | None) -> str | None:
    return (category_filter or "").strip() or None


def search_output_path(query: str, k: int = 5, category_filter: str | None = None) -> str:
    """Stable hashed output path for a natural-language search request."""
    payload = json.dumps(
        [query.strip(), k, normalize_filter(category_filter)],
        ensure_ascii=False,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"{SEARCH_DIR}/{digest}.json"


def build_item_tools(index: ItemIndex, workspace: Path) -> list[BaseTool]:
    """Build the tool list for the item agent; all file writes go through one Sandbox."""
    sandbox = Sandbox(workspace)

    @tool
    def list_products(limit: int = 20) -> list[dict[str, Any]]:
        """List catalog products with id, title, category, sub_category, brand (limit 1..100)."""
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100")
        return index.list_products(limit)

    @tool
    def get_product(product_id: str) -> dict[str, Any]:
        """Get full catalog data for one product by product_id (for example P001)."""
        product = index.get(product_id)
        return {
            "product_id": product.product_id,
            "title": product.title,
            "category": product.category,
            "sub_category": product.sub_category,
            "brand": product.brand,
            "description": product.description,
            "tags": list(product.tags),
            "price_vnd": product.price_vnd,
            "rating": product.rating,
            "review_count": product.review_count,
        }

    @tool
    def compute_item_vector(product_id: str) -> dict[str, Any]:
        """Compute the content-based TF-IDF vector for a product and write vectors/<product_id>.json."""
        vector = index.vector_for(product_id)
        output_path = vector_output_path(vector.product_id)
        payload = json.dumps(vector.model_dump(), ensure_ascii=False, indent=2)
        sandbox.write_text(output_path, payload)

        top_terms = sorted(vector.vector.items(), key=lambda pair: (-pair[1], pair[0]))[:8]
        return {
            "product_id": vector.product_id,
            "vector_space_id": vector.vector_space_id,
            "dim": vector.dim,
            "nonzero_terms": len(vector.vector),
            "normalized": vector.normalized,
            "top_terms": [{"term": term, "weight": round(weight, 6)} for term, weight in top_terms],
            "output_path": output_path,
        }

    @tool
    def find_similar_items(
        product_id: str,
        k: int = 5,
        category_filter: str | None = None,
    ) -> dict[str, Any]:
        """Find up to k catalog items most similar to product_id by content-based cosine similarity and write similar/<product_id>.json."""
        payload = index.similar_payload(product_id, k=k, category_filter=category_filter)
        output_path = similar_output_path(payload.seed_product_id)
        sandbox.write_text(
            output_path,
            json.dumps(payload.model_dump(), ensure_ascii=False, indent=2),
        )
        return {
            "seed_product_id": payload.seed_product_id,
            "vector_space_id": payload.vector_space_id,
            "dim": payload.dim,
            "k": payload.k,
            "category_filter": payload.category_filter,
            "count": len(payload.items),
            "items": [item.model_dump() for item in payload.items],
            "output_path": output_path,
        }

    @tool
    def search_items(
        query: str,
        k: int = 5,
        category_filter: str | None = None,
    ) -> dict[str, Any]:
        """Search catalog items by natural-language/query text using TF-IDF cosine similarity and write search/<hash>.json."""
        payload = index.search_payload(query, k=k, category_filter=category_filter)
        output_path = search_output_path(payload.query, payload.k, payload.category_filter)
        sandbox.write_text(
            output_path,
            json.dumps(payload.model_dump(), ensure_ascii=False, indent=2),
        )
        return {
            "query": payload.query,
            "vector_space_id": payload.vector_space_id,
            "dim": payload.dim,
            "k": payload.k,
            "category_filter": payload.category_filter,
            "count": len(payload.items),
            "items": [item.model_dump() for item in payload.items],
            "output_path": output_path,
        }

    return [list_products, get_product, compute_item_vector, find_similar_items, search_items]
