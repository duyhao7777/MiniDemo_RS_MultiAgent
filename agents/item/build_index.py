"""Build the shared TF-IDF vector space artifact without calling the LLM.

Usage (from repo root): python -m agents.item.build_index
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import DEFAULT_ARTIFACT_PATH, DEFAULT_CATALOG_PATH
from .vector_space import ensure_vector_space, load_catalog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the shared item TF-IDF vector space artifact.")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT_PATH)
    args = parser.parse_args(argv)

    products = load_catalog(args.catalog)
    space = ensure_vector_space(args.catalog, args.artifact)
    print(f"Products        : {len(products)}")
    print(f"Dimension       : {space.dim}")
    print(f"Vector space id : {space.vector_space_id}")
    print(f"Artifact        : {args.artifact}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
