"""Standalone Scientific Evaluation & Ablation Framework for Domain-Specific Agent.

Evaluates on independent synthetic PoC dataset (data/sample_items.json,
data/benchmark_queries.json, data/ground_truth.json) using query-aware
TF-IDF baseline ranking and independent ground-truth labels (NEVER agent._evidence()).

Compares:
  A. Ranking-only baseline (stdlib TF-IDF)
  B. Rule-based Domain Agent (full: hard constraints + domain scoring)
  C. Rule-based Ablation (without hard constraints)
  D. Gemini Domain Agent (MockLLM contract test by default; real Gemini only with --live)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

from domain_specific_agent import (
    ContractError,
    DomainSpecificAgent,
    GeminiClient,
    GeminiDomainAgent,
    GeminiError,
    MockLLM,
)
from domain_specific_agent.baseline import load_sample_items, tfidf_baseline_rank

DATA_DIR = Path(__file__).resolve().parent / "data"


def _dcg(rels: list[int]) -> float:
    return sum((2**r - 1) / math.log2(idx + 2) for idx, r in enumerate(rels))


def _ndcg_at_k(ranked_ids: list[str], relevant: dict[str, int], k: int) -> float:
    if not relevant:
        return 1.0 if not ranked_ids else 0.0
    actual = [relevant.get(iid, 0) for iid in ranked_ids[:k]]
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = _dcg(ideal)
    return _dcg(actual) / idcg if idcg > 0 else 0.0


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)
    return s[idx]


def evaluate_config(
    name: str,
    runner,
    items: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    ground_truth: dict[str, dict[str, Any]],
    top_k: int,
) -> dict[str, Any]:
    items_by_id = {it["item_id"]: it for it in items}

    p_scores: list[float] = []
    r_scores: list[float] = []
    ndcg_scores: list[float] = []
    attr_tp = attr_fp = attr_fn = 0
    violation_queries = 0
    violation_applicable = 0
    ptype_correct = 0
    ptype_total = 0
    hallucinated_items = 0
    total_returned = 0
    no_match_correct = 0
    no_match_total = 0
    transform_valid = 0
    transform_total = 0
    contract_ok = 0
    errors = 0
    total_llm_calls = 0
    latencies: list[float] = []

    for q_obj in queries:
        qid = q_obj["query_id"]
        q_text = q_obj["query"]
        gt = ground_truth[qid]
        baseline_ranked = tfidf_baseline_rank(items, q_text)
        valid_pool_ids = {x["item_id"] for x in baseline_ranked}

        t0 = time.perf_counter()
        try:
            out = runner(baseline_ranked, q_text, top_k)
            ms = (time.perf_counter() - t0) * 1000
            latencies.append(ms)
            contract_ok += 1
        except (GeminiError, ContractError, ValueError):
            latencies.append((time.perf_counter() - t0) * 1000)
            errors += 1
            continue

        selected_ids: list[str] = out["selected_ids"]
        active_rules: set[str] = set(out.get("active_rules", []))
        mode: str = out.get("mode", "shortlist")
        total_llm_calls += int(out.get("llm_calls", 0))

        # Hallucination check
        for iid in selected_ids:
            total_returned += 1
            if iid not in valid_pool_ids:
                hallucinated_items += 1

        # Attribute F1 (rule detection vs ground truth expected_rules)
        exp_rules = set(gt["expected_rules"])
        attr_tp += len(active_rules & exp_rules)
        attr_fp += len(active_rules - exp_rules)
        attr_fn += len(exp_rules - active_rules)

        # No-match accuracy
        if gt["expect_no_match"]:
            no_match_total += 1
            if len(selected_ids) == 0:
                no_match_correct += 1
        else:
            # Ranking metrics on queries with relevant items
            rel_map: dict[str, int] = gt["relevant"]
            if rel_map:
                top_ids = selected_ids[:top_k]
                hits = sum(1 for iid in top_ids if iid in rel_map)
                denom_k = max(1, min(top_k, len(top_ids))) if top_ids else top_k
                p_scores.append(hits / denom_k if top_ids else 0.0)
                r_scores.append(hits / len(rel_map))
                ndcg_scores.append(_ndcg_at_k(top_ids, rel_map, top_k))

        # Constraint violation rate (never allow empty output on matchable queries to fake 0%)
        forbidden = set(gt["forbidden"])
        if forbidden:
            violation_applicable += 1
            violated = any(iid in forbidden for iid in selected_ids)
            if violated or (not gt["expect_no_match"] and len(selected_ids) == 0 and bool(gt["relevant"])):
                violation_queries += 1

        # Product type accuracy
        exp_ptypes = set(gt["expected_product_types"])
        if exp_ptypes and selected_ids:
            for iid in selected_ids:
                ptype_total += 1
                actual_pt = items_by_id.get(iid, {}).get("product_type", "")
                if actual_pt in exp_ptypes:
                    ptype_correct += 1

        # Transformation validity
        exp_mode = gt["expected_mode"]
        if exp_mode in ("category_groups", "product_comparison"):
            transform_total += 1
            if mode == exp_mode:
                if exp_mode == "category_groups" and out.get("groups"):
                    transform_valid += 1
                elif exp_mode == "product_comparison" and out.get("comparison"):
                    transform_valid += 1

    attr_prec = attr_tp / (attr_tp + attr_fp) if (attr_tp + attr_fp) else 0.0
    attr_rec = attr_tp / (attr_tp + attr_fn) if (attr_tp + attr_fn) else 0.0
    attr_f1 = (
        2 * attr_prec * attr_rec / (attr_prec + attr_rec)
        if (attr_prec + attr_rec)
        else 0.0
    )
    n_q = len(queries) or 1

    return {
        "configuration": name,
        "precision_at_k": round(sum(p_scores) / len(p_scores), 4) if p_scores else 0.0,
        "recall_at_k": round(sum(r_scores) / len(r_scores), 4) if r_scores else 0.0,
        "ndcg_at_k": round(sum(ndcg_scores) / len(ndcg_scores), 4) if ndcg_scores else 0.0,
        "attribute_precision": round(attr_prec, 4),
        "attribute_recall": round(attr_rec, 4),
        "attribute_f1": round(attr_f1, 4),
        "constraint_violation_rate": round(
            violation_queries / violation_applicable, 4
        )
        if violation_applicable
        else 0.0,
        "product_type_accuracy": round(ptype_correct / ptype_total, 4)
        if ptype_total
        else 0.0,
        "no_match_accuracy": round(no_match_correct / no_match_total, 4)
        if no_match_total
        else 0.0,
        "hallucinated_id_rate": round(hallucinated_items / total_returned, 4)
        if total_returned
        else 0.0,
        "transformation_validity": round(transform_valid / transform_total, 4)
        if transform_total
        else 0.0,
        "output_contract_success_rate": round(contract_ok / n_q, 4),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": round(_p95(latencies), 2),
        "avg_llm_calls": round(total_llm_calls / n_q, 2),
        "error_rate": round(errors / n_q, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--domain", default="all_beauty")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run live Gemini API evaluation (requires GEMINI_API_KEY in .env).",
    )
    parser.add_argument("--model", help="Optional Gemini model override for --live")
    args = parser.parse_args()

    items = load_sample_items()
    queries = json.loads(
        (DATA_DIR / "benchmark_queries.json").read_text(encoding="utf-8-sig")
    )["queries"]
    gt = json.loads(
        (DATA_DIR / "ground_truth.json").read_text(encoding="utf-8-sig")
    )["ground_truth"]

    rule_agent = DomainSpecificAgent(domain=args.domain)
    llm = GeminiClient(args.model) if args.live else MockLLM(domain=args.domain)
    gemini_agent = GeminiDomainAgent(llm, domain=args.domain, fallback_policy="strict")

    def run_baseline(ranked, q, k):
        return {
            "selected_ids": [x["item_id"] for x in ranked[:k]],
            "active_rules": [],
            "mode": "shortlist",
            "llm_calls": 0,
        }

    def run_rule_full(ranked, q, k):
        res = rule_agent.refine_full(ranked, q, top_k=k)
        return {
            "selected_ids": [x.item_id for x in res.items],
            "active_rules": list(res.active_rules),
            "mode": res.mode,
            "groups": list(res.groups),
            "comparison": res.comparison,
            "llm_calls": 0,
        }

    def run_rule_no_hard(ranked, q, k):
        res = rule_agent.refine_full(ranked, q, top_k=k, enforce_hard_constraints=False)
        return {
            "selected_ids": [x.item_id for x in res.items],
            "active_rules": list(res.active_rules),
            "mode": res.mode,
            "groups": list(res.groups),
            "comparison": res.comparison,
            "llm_calls": 0,
        }

    def run_gemini(ranked, q, k):
        res = gemini_agent.refine(ranked, q, top_k=k, raw_query=q)
        return {
            "selected_ids": [x.item_id for x in res.items],
            "active_rules": list(res.active_rules),
            "mode": res.mode,
            "groups": list(res.groups),
            "comparison": res.comparison,
            "llm_calls": res.llm_calls,
        }

    results = [
        evaluate_config("A_ranking_only_baseline", run_baseline, items, queries, gt, args.top_k),
        evaluate_config("B_rule_based_domain_agent", run_rule_full, items, queries, gt, args.top_k),
        evaluate_config("C_ablation_no_hard_constraints", run_rule_no_hard, items, queries, gt, args.top_k),
        evaluate_config(
            "D_gemini_live_agent" if args.live else "D_gemini_mock_contract_test",
            run_gemini,
            items,
            queries,
            gt,
            args.top_k,
        ),
    ]

    report = {
        "domain": args.domain,
        "top_k": args.top_k,
        "num_items": len(items),
        "num_queries": len(queries),
        "dataset_note": "Synthetic All_Beauty PoC benchmark with independently authored ground truth (not human-annotated production data).",
        "live_gemini_status": (
            f"Evaluated with live Gemini ({getattr(llm, 'model', 'unknown')})"
            if args.live
            else "Not evaluated with live Gemini (D uses offline MockLLM contract test only)."
        ),
        "results": results,
    }

    json_out = DATA_DIR / "eval_results.json"
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")

    csv_out = DATA_DIR / "eval_results.csv"
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(json.dumps(report, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
