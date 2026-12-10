"""Ablation điều phối (thành viên 4 - Cường).

So sánh pipeline đa-agent hiện tại với baseline đơn khối trên cùng catalog
và cùng query, KHÔNG phụ thuộc code của thành viên 3 (không import
model_config/text_processing hay experiments.metrics nếu chưa có).

Chạy: python -m experiments.run_coordination_ablation [--k 5]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from agents import BASELINE_CONFIG, CoordinatorAgent, load_catalog

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "data" / "catalog.csv"

SAMPLE_QUERIES = [
    {"id": "seed-only", "seed_product_id": "P001", "preferences": "", "preferred_category": None},
    {"id": "free-text", "seed_product_id": None, "preferences": "moisturizing hair shampoo", "preferred_category": None},
    {"id": "seed+category-boost", "seed_product_id": "P001", "preferences": "", "preferred_category": "Skin Care"},
    {"id": "mixed", "seed_product_id": "P024", "preferences": "hydrating conditioner", "preferred_category": None},
]


def monolithic_recommend(products, seed_product_id=None, preferences="", preferred_category=None, limit=5, use_bonus=True):
    """Baseline đơn khối: 1 hàm làm hết, cùng TF-IDF params với CatalogAgent main."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    by_id = {p.product_id: p for p in products}
    if seed_product_id is not None and seed_product_id not in by_id:
        raise ValueError(f"Unknown seed product_id: {seed_product_id}")
    seed = by_id.get(seed_product_id) if seed_product_id else None
    query_text = " ".join(
        part for part in ((seed.searchable_text if seed else ""), (preferences or "").strip()) if part
    )
    if not query_text:
        raise ValueError("Choose a seed product or enter a preference query")

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        strip_accents="unicode",
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    matrix = vectorizer.fit_transform([p.searchable_text for p in products])
    qv = vectorizer.transform([query_text])
    scores = (qv @ matrix.T).toarray().ravel()

    rows = []
    for i, p in enumerate(products):
        if p.product_id == seed_product_id:
            continue
        bonus = 0.12 if (use_bonus and preferred_category and p.category == preferred_category) else 0.0
        score = min(1.0, float(scores[i]) * 0.88 + bonus)
        rows.append((score, float(scores[i]), p))
    rows.sort(key=lambda r: (-r[0], r[2].product_id))
    return rows[:limit]


def run_case(coordinator, products, query, k):
    t0 = time.perf_counter()
    recs, metrics, trace = coordinator.recommend_with_trace(
        seed_product_id=query.get("seed_product_id"),
        preferences=query.get("preferences", ""),
        preferred_category=query.get("preferred_category"),
        limit=k,
    )
    pipe_ms = (time.perf_counter() - t0) * 1000
    pipe_ids = [r.product.product_id for r in recs]

    t0 = time.perf_counter()
    mono = monolithic_recommend(products, limit=k, **{k_: v for k_, v in query.items() if k_ != "id"}, use_bonus=True)
    mono_ms = (time.perf_counter() - t0) * 1000
    mono_ids = [p.product_id for _, _, p in mono]

    t0 = time.perf_counter()
    mono_nb = monolithic_recommend(products, limit=k, **{k_: v for k_, v in query.items() if k_ != "id"}, use_bonus=False)
    mono_nb_ms = (time.perf_counter() - t0) * 1000
    mono_nb_ids = [p.product_id for _, _, p in mono_nb]

    return {
        "id": query["id"],
        "pipeline_ids": pipe_ids,
        "monolith_ids": mono_ids,
        "monolith_no_bonus_ids": mono_nb_ids,
        "same_order_vs_monolith": pipe_ids == mono_ids,
        "bonus_changes_order": mono_ids != mono_nb_ids,
        "pipeline_ms": pipe_ms,
        "monolith_ms": mono_ms,
        "trace_total_ms": trace.total_ms,
        "mean_relevance": metrics.mean_relevance,
        "diversity": metrics.intra_list_diversity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation pipeline agent vs monolith (Cuong).")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    products = load_catalog(CATALOG_PATH)
    # Dùng cùng cấu hình baseline với monolithic_recommend để tách biệt tác động điều phối.
    coordinator = CoordinatorAgent(products, config=BASELINE_CONFIG)
    rows = [run_case(coordinator, products, q, args.k) for q in SAMPLE_QUERIES]

    print(f"# Ablation điều phối (K={args.k})")
    print("- Pipeline: Coordinator đủ 5 agent. Monolith: 1 hàm cùng TF-IDF + bonus.")
    print("- Monolith-no-bonus: bỏ +0.12 để đo tác động RankingAgent.\n")
    for r in rows:
        print(f"## {r['id']}")
        print(f"- pipeline: {r['pipeline_ids']}")
        print(f"- monolith: {r['monolith_ids']} (khớp pipeline: {r['same_order_vs_monolith']})")
        print(f"- monolith-no-bonus: {r['monolith_no_bonus_ids']} (bonus làm đổi thứ tự: {r['bonus_changes_order']})")
        print(f"- latency: pipeline {r['pipeline_ms']:.2f}ms vs monolith {r['monolith_ms']:.2f}ms | relevance {r['mean_relevance']:.3f} diversity {r['diversity']:.3f}")
        print()
    n_same = sum(r["same_order_vs_monolith"] for r in rows)
    print(f"Kết luận: pipeline == monolith trên {n_same}/{len(rows)} query (kỳ vọng 100% khi cùng công thức).")


if __name__ == "__main__":
    main()
