"""CLI runner for InterpreterAgent (matches agents/item/main.py convention)."""

from __future__ import annotations

import argparse
import json
import sys

from .agent import InterpreterAgent
from .schemas import ALL_BEAUTY_DOMAIN, DomainContext


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Interpreter Agent Harness on one query.")
    parser.add_argument("query", nargs="?", default="Tìm dầu gội cho tóc dầu dưới 250000 VND")
    parser.add_argument("--model", default=None, help="Override LLM model.")
    parser.add_argument("--echo-trace", action="store_true", help="Print JSONL trace events live.")
    parser.add_argument("--generic-domain", action="store_true", help="Use generic DomainContext.")
    args = parser.parse_args()

    domain = DomainContext() if args.generic_domain else ALL_BEAUTY_DOMAIN
    try:
        agent = InterpreterAgent.from_env(
            default_domain=domain,
            model=args.model,
            echo_trace=args.echo_trace,
        )
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    res = agent.interpret_with_trace(args.query)
    print(f"Reason      : {res.run.reason.value}")
    print(f"Detail      : {res.run.detail}")
    print(f"Steps       : {res.run.steps} (verify_failures={res.run.verify_failures})")
    print(f"Tokens      : input={res.run.input_tokens}, output={res.run.output_tokens}")
    print(f"Elapsed     : {res.run.elapsed_s:.3f}s")
    print(f"Trace       : {res.run.trace_path}")
    print(json.dumps(res.request.model_dump(), ensure_ascii=False, indent=2))
    return 0 if res.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
