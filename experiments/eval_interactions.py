"""Đánh giá offline trên lịch sử tương tác thực tế từ `data/user_interactions.csv`.

Với mỗi người dùng có >= 2 giao dịch theo thứ tự thời gian và có ít nhất 1 sản phẩm
đánh giá tích cực ở các lượt sau (rating >= 4.0):
- Dùng sản phẩm đầu tiên làm `seed_product_id`.
- Các sản phẩm tích cực còn lại làm ground-truth (rating >= 4.5 -> gain 2,
  4.0 <= rating < 4.5 -> gain 1).

Chạy: python -m experiments.eval_interactions [--k 10]
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean

from agents import BASELINE_CONFIG, DEFAULT_CONFIG, CoordinatorAgent, RecommenderConfig, load_catalog

from .metrics import ndcg_at_k, recall_at_k, reciprocal_rank

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "data" / "catalog.csv"
INTERACTIONS_PATH = ROOT / "data" / "user_interactions.csv"


def load_interaction_cases(
    path: Path = INTERACTIONS_PATH,
    min_positive_rating: float = 4.0,
) -> list[dict]:
    by_user: dict[str, list[dict]] = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            by_user[row["user_id"].strip()].append(row)

    cases: list[dict] = []
    for user_id, rows in sorted(by_user.items()):
        rows.sort(key=lambda r: r["timestamp"])
        if len(rows) < 2:
            continue
        seed_id = rows[0]["product_id"].strip()
        relevance: dict[str, int] = {}
        for row in rows[1:]:
            pid = row["product_id"].strip()
            rating = float(row["rating"])
            if pid != seed_id and rating >= min_positive_rating:
                relevance[pid] = 2 if rating >= 4.5 else 1
        if relevance:
            cases.append(
                {
                    "user_id": user_id,
                    "seed_product_id": seed_id,
                    "relevance": relevance,
                }
            )
    return cases


def evaluate_interactions(
    config: RecommenderConfig,
    products,
    cases: list[dict],
    k: int,
) -> dict[str, float]:
    coordinator = CoordinatorAgent(products, config)
    hits, recalls, ndcgs, mrrs = [], [], [], []
    for case in cases:
        recs, _ = coordinator.recommend(
            seed_product_id=case["seed_product_id"],
            limit=k,
        )
        ranked = [r.product.product_id for r in recs]
        relevance = case["relevance"]
        hits.append(1.0 if any(pid in relevance for pid in ranked) else 0.0)
        recalls.append(recall_at_k(ranked, relevance, k))
        ndcgs.append(ndcg_at_k(ranked, relevance, k))
        mrrs.append(reciprocal_rank(ranked, relevance))

    return {
        "hit_rate": mean(hits),
        "recall": mean(recalls),
        "ndcg": mean(ndcgs),
        "mrr": mean(mrrs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    products = load_catalog(CATALOG_PATH)
    cases = load_interaction_cases(INTERACTIONS_PATH)
    variants = [
        replace(BASELINE_CONFIG, name="V0 baseline"),
        replace(DEFAULT_CONFIG, name="DEFAULT_CONFIG (sublinear + en-sw)"),
        replace(
            BASELINE_CONFIG,
            name="fields-weighted (tuned)",
            normalize_vietnamese=True,
            field_weights={"title": 3.0, "category": 1.0, "brand": 0.0, "description": 2.0, "tags": 1.0},
        ),
    ]

    print(f"# Đánh giá trên lịch sử tương tác thật (users={len(cases)}, K={args.k})\n")
    print(f"| Biến thể | HitRate@{args.k} | Recall@{args.k} | NDCG@{args.k} | MRR |")
    print("|---|---|---|---|---|")
    for cfg in variants:
        res = evaluate_interactions(cfg, products, cases, args.k)
        print(
            f"| {cfg.name} | {res['hit_rate']:.3f} | {res['recall']:.3f} | "
            f"{res['ndcg']:.3f} | {res['mrr']:.3f} |"
        )


if __name__ == "__main__":
    main()
