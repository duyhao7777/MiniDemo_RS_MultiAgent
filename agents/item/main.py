"""Run the item agent once: vectorize, find similar items, or search by text.

Examples (from repo root):
    python -m agents.item.main P001
    python -m agents.item.main P001 --similar --k 5
    python -m agents.item.main P001 --similar --k 3 --category "Hair Care"
    python -m agents.item.main --query "dầu gội cho tóc dầu" --k 5
    python -m agents.item.main --query "son môi màu đỏ" --k 3 --category "Makeup"
"""

from __future__ import annotations

import argparse
import sys

from .agent import ItemAgent
from .config import MISSING_API_KEY_MESSAGE, Config
from .tools.items import search_output_path


def _print_run(run) -> None:
    print(f"Reason      : {run.reason.value}")
    print(f"Detail      : {run.detail}")
    print(f"Steps       : {run.steps} steps, {run.tool_calls} tool calls")
    print(f"Tokens      : input={run.input_tokens}, output={run.output_tokens}")
    print(f"Elapsed     : {run.elapsed_s}s")
    print(f"Trace       : {run.trace_path}")


def _print_items(items) -> None:
    for rank, item in enumerate(items, start=1):
        print(
            f"  {rank}. {item.product_id} | {item.similarity:.4f} | "
            f"[{item.category}] {item.title}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the item agent to vectorize, find similar items, or search.")
    parser.add_argument("product_id", nargs="?", default="P001", help="Catalog product_id (default: P001)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--similar",
        action="store_true",
        help="Run the full agent to find similar items (item-item cosine) instead of vectorizing.",
    )
    mode.add_argument(
        "--query",
        help="Run the full agent to search items using a natural-language query (TF-IDF cosine).",
    )
    parser.add_argument("--k", type=int, default=5, help="Number of items for --similar/--query (default: 5)")
    parser.add_argument("--category", default=None, help="Optional category filter for --similar/--query")
    args = parser.parse_args(argv)

    config = Config()
    if not config.api_key:
        print(MISSING_API_KEY_MESSAGE)
        return 2

    try:
        agent = ItemAgent(config)
        if args.query is not None:
            if not args.query.strip():
                raise ValueError("query must not be empty")
            result = agent.search_query(args.query, k=args.k, category_filter=args.category)
        elif args.similar:
            result = agent.similarize(args.product_id, k=args.k, category_filter=args.category)
        else:
            result = agent.vectorize(args.product_id)
    except (FileNotFoundError, ValueError, TypeError) as exc:
        print(f"Error: {exc}")
        return 2

    run = result.run
    print("\n=== Result ===")
    _print_run(run)

    if args.query is not None:
        matches = result.matches
        if matches is not None:
            print(f"Query       : {matches.query}")
            print(f"Space id    : {matches.vector_space_id}")
            print(f"Dimension   : {matches.dim}")
            print(f"k / filter  : {matches.k} / {matches.category_filter or '(none)'}")
            print(f"Matches ({len(matches.items)}):")
            _print_items(matches.items)
            output_path = search_output_path(matches.query, matches.k, matches.category_filter)
            print(f"Search file : {config.workspace / output_path}")
        elif run.answer is not None:
            print(f"Answer      : {run.answer.answer}")
    elif args.similar:
        similar = result.similar
        if similar is not None:
            print(f"Seed        : {similar.seed_product_id}")
            print(f"Space id    : {similar.vector_space_id}")
            print(f"Dimension   : {similar.dim}")
            print(f"k / filter  : {similar.k} / {similar.category_filter or '(none)'}")
            print(f"Similar ({len(similar.items)}):")
            _print_items(similar.items)
            print(
                "Similar file: "
                f"{config.workspace / 'similar' / f'{similar.seed_product_id}.json'}"
            )
        elif run.answer is not None:
            print(f"Answer      : {run.answer.answer}")
    else:
        item = result.item
        if item is not None:
            top_terms = sorted(item.vector.items(), key=lambda pair: (-pair[1], pair[0]))[:10]
            print(f"Product     : {item.product_id}")
            print(f"Space id    : {item.vector_space_id}")
            print(f"Dimension   : {item.dim}")
            print(f"Non-zero    : {len(item.vector)} terms")
            print(
                "Top terms   : "
                + ", ".join(f"{term}={weight:.4f}" for term, weight in top_terms)
            )
            print(f"Vector file : {config.workspace / 'vectors' / f'{item.product_id}.json'}")
        elif run.answer is not None:
            print(f"Answer      : {run.answer.answer}")

    return 0 if result.completed else 1


if __name__ == "__main__":
    sys.exit(main())
