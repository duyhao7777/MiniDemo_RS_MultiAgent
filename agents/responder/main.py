"""CLI runner for ResponderAgent (matches agents/item/main.py convention)."""

from __future__ import annotations

import argparse
import sys

from .agent import ResponderAgent


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Responder Agent Harness on sample items.")
    parser.add_argument("query", nargs="?", default="Gợi ý dầu gội cho tóc dầu dưới 250000 VND")
    parser.add_argument("--intent", default="recommend")
    parser.add_argument("--model", default=None)
    parser.add_argument("--echo-trace", action="store_true")
    args = parser.parse_args()

    try:
        agent = ResponderAgent.from_env(model=args.model, echo_trace=args.echo_trace)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    sample_items = [
        {
            "item_id": "P001",
            "title": "Dầu gội Bạch Mai Quả Bơ & Dừa – 650ml",
            "brand": "Bạch Mai",
            "category": "Hair Care",
            "price": 195000,
            "currency": "VND",
            "rating": 4.7,
            "review_count": 1175,
            "reason": "Kiểm soát dầu thừa, giữ tóc bồng xốp lâu cho tóc dầu nhanh bết.",
        },
        {
            "item_id": "P003",
            "title": "Dầu gội Bạch Mai Oải Hương & Gỗ Thông – 650ml",
            "brand": "Bạch Mai",
            "category": "Hair Care",
            "price": 220000,
            "currency": "VND",
            "rating": 4.9,
            "review_count": 199,
            "reason": "Không paraben/silicone/dầu khoáng, phù hợp tóc dầu nhanh bết.",
        },
    ]

    res = agent.respond_with_trace(
        user_query=args.query,
        intent=args.intent,
        language="vi",
        recommended_items=sample_items,
    )
    print(f"Reason      : {res.run.reason.value}")
    print(f"Mode        : {res.output.mode}")
    print(f"Grounded    : {res.output.grounding_verified}")
    print(f"Steps       : {res.run.steps} (verify_failures={res.run.verify_failures})")
    print(f"Tokens      : input={res.run.input_tokens}, output={res.run.output_tokens}")
    print(f"Elapsed     : {res.run.elapsed_s:.3f}s")
    print(f"Trace       : {res.run.trace_path}")
    print("\n" + res.output.message)
    return 0 if res.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
