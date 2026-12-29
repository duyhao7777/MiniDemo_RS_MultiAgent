"""Unified CLI entry point for the Domain-Specific Agent (matching agents/item/main.py).

Examples (from agents/Domain-Specific Agent/):
    python main.py --query "waterproof mascara" --top-k 3
    python main.py --query "must be fragrance-free moisturizer for dry skin" --top-k 3 --echo-trace
    python main.py --query "compare these moisturizers based on fragrance and hydration" --top-k 3
    python main.py --rule-based --query "group waterproof products by category" --top-k 4
    python main.py --live --query "waterproof mascara" --top-k 3
    python main.py --list-models
"""
from __future__ import annotations

import argparse
import json
import sys

from domain_specific_agent import (
    Config,
    ContractError,
    GeminiClient,
    GeminiDomainAgent,
    GeminiError,
    build_model,
)
from domain_specific_agent.baseline import load_sample_items, tfidf_baseline_rank


def _print_run(run_result) -> None:
    run = run_result.run
    print(f"Reason      : {run.reason.value}")
    print(f"Detail      : {run.detail}")
    print(f"Steps       : {run.steps} steps, {run.tool_calls} tool calls, {run.llm_calls} LLM calls")
    print(f"Elapsed     : {run.elapsed_s}s")
    print(f"Trace       : {run.trace_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the Domain-Specific Agent via the Model + Harness runtime."
    )
    parser.add_argument("--query", default="waterproof mascara", help="Natural-language user query")
    parser.add_argument("--top-k", type=int, default=3, help="Number of refined items (default: 3)")
    parser.add_argument("--domain", default="all_beauty", help="Domain ID or config directory path")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--rule-based",
        action="store_true",
        help="Run deterministic rule-based mode inside the harness (0 LLM calls, offline).",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Use live Gemini API (requires GEMINI_API_KEY and GEMINI_MODEL in .env).",
    )
    mode.add_argument(
        "--list-models",
        action="store_true",
        help="List available Gemini models from your API key.",
    )
    parser.add_argument("--model", default=None, help="Optional Gemini model override for --live")
    parser.add_argument(
        "--fallback",
        choices=("strict", "rule_based_fallback"),
        default="strict",
        help="Fallback policy when LLM fails (default: strict)",
    )
    parser.add_argument("--echo-trace", action="store_true", help="Echo harness trace events to console")
    parser.add_argument("--json", action="store_true", help="Print full structured JSON output")
    args = parser.parse_args(argv)

    try:
        if args.list_models:
            print("\n".join(GeminiClient(args.model).models()))
            return 0

        cfg = Config(
            domain=args.domain,
            fallback_policy=args.fallback,
            echo_trace=args.echo_trace,
            model=args.model or Config().model,
        )
        items = load_sample_items(cfg.data_path)
        candidates = tfidf_baseline_rank(items, args.query)

        use_llm = not args.rule_based
        llm = build_model(cfg, mock=not args.live)
        agent = GeminiDomainAgent(
            llm=llm,
            domain=cfg.domain,
            fallback_policy=cfg.fallback_policy,
            config=cfg,
        )
        run_result = agent.run_with_harness(
            candidates,
            args.query,
            top_k=args.top_k,
            raw_query=args.query,
            use_llm=use_llm,
        )
    except (GeminiError, ContractError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(run_result.to_dict(), indent=2, ensure_ascii=False))
        return 0 if run_result.completed else 1

    provider = "rule_based (0 LLM)" if args.rule_based else ("Gemini (live)" if args.live else "MockLLM (offline)")
    print("\n=== Result ===")
    print(f"Provider    : {provider}")
    _print_run(run_result)
    res = run_result.result
    if res is not None:
        print(f"Domain      : {res.domain} (v{res.domain_version})")
        print(f"Mode/Status : {res.mode} / {res.status}")
        print(f"Active rules: {', '.join(res.active_rules) if res.active_rules else '(none)'}")
        print(f"Eligible    : {res.eligible_count}/{res.candidate_count} (rejected: {len(res.rejection_summary)})")
        print(f"Selected ({len(res.items)}):")
        for idx, item in enumerate(res.items, start=1):
            print(
                f"  {idx}. {item.item_id} | base={item.base_score:.4f} -> final={item.adjusted_score:.4f} | "
                f"type={item.detected_product_type or '-'} | {item.selection_reason}"
            )
        if res.groups:
            print("Groups:")
            for g in res.groups:
                print(f"  - {g['category']}: {g['product_ids']}")
        if res.comparison:
            print(f"Comparison  : attributes={res.comparison.get('attributes', [])}")
        if run_result.output_path:
            print(f"Artifact    : {cfg.workspace / run_result.output_path}")
    return 0 if run_result.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
