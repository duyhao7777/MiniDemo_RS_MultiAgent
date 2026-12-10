"""So sánh các biến thể mô hình gợi ý trên cùng catalog và cùng tập query.

Chạy:  python -m experiments.run_experiments [--k 5] [--no-write]

Quy trình:
1. Đánh giá các biến thể cố định (baseline, chuẩn hóa tiếng Việt, sublinear TF, ...).
2. Grid search trọng số trường (title/category/brand/description/tags) CHỈ trên split dev.
3. Báo cáo mọi biến thể trên dev và test; cấu hình tốt nhất được chọn theo NDCG@K dev.
Kết quả ghi vào experiments/results.md và experiments/results.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

from agents import BASELINE_CONFIG, CoordinatorAgent, RecommenderConfig, load_catalog

from .metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "data" / "catalog.csv"
QUERIES_PATH = Path(__file__).with_name("queries.json")
SPLITS = ("dev", "test")

GRID = {
    "title": (1.0, 2.0, 3.0),
    "category": (0.5, 1.0, 2.0),
    "brand": (0.0, 0.5),
    "description": (0.5, 1.0, 2.0),
    "tags": (1.0, 2.0, 3.0),
}
EQUAL_WEIGHTS = {name: 1.0 for name in GRID}


def load_queries(path: Path = QUERIES_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["queries"]


def evaluate(config: RecommenderConfig, products, queries: list[dict], k: int) -> dict:
    coordinator = CoordinatorAgent(products, config)
    rows, recommended_ids, diversities = [], set(), []
    for query in queries:
        results, metrics = coordinator.recommend(
            seed_product_id=query.get("seed_product_id"),
            preferences=query.get("preferences", ""),
            limit=k,
        )
        ranked = [item.product.product_id for item in results]
        relevance = query["relevance"]
        recommended_ids.update(ranked)
        diversities.append(metrics.intra_list_diversity)
        rows.append(
            {
                "id": query["id"],
                "precision": precision_at_k(ranked, relevance, k),
                "recall": recall_at_k(ranked, relevance, k),
                "ndcg": ndcg_at_k(ranked, relevance, k),
                "mrr": reciprocal_rank(ranked, relevance),
                "ranked": ranked,
            }
        )
    return {
        "precision": mean(row["precision"] for row in rows),
        "recall": mean(row["recall"] for row in rows),
        "ndcg": mean(row["ndcg"] for row in rows),
        "mrr": mean(row["mrr"] for row in rows),
        "coverage": len(recommended_ids) / len(products),
        "diversity": mean(diversities),
        "per_query": rows,
    }


def grid_search(
    products,
    dev_queries: list[dict],
    k: int,
    normalize: bool,
    stop_words: str | None = None,
) -> RecommenderConfig:
    best_config, best_key = None, None
    names = list(GRID)
    for values in itertools.product(*(GRID[name] for name in names)):
        config = RecommenderConfig(
            name="grid",
            normalize_vietnamese=normalize,
            field_weights=dict(zip(names, values)),
            stop_words=stop_words,
        )
        result = evaluate(config, products, dev_queries, k)
        key = (round(result["ndcg"], 6), round(result["mrr"], 6))
        if best_key is None or key > best_key:  # giữ cấu hình đầu tiên khi hòa
            best_config, best_key = config, key
    assert best_config is not None
    return best_config


def build_variants(products, queries: list[dict], k: int) -> list[RecommenderConfig]:
    dev_queries = [query for query in queries if query["split"] == "dev"]
    vi = replace(BASELINE_CONFIG, name="V1 vi-norm", normalize_vietnamese=True)
    sublinear_en = replace(
        vi,
        name="V4 vi-norm + sublinear-tf + english stop-words",
        sublinear_tf=True,
        stop_words="english",
    )
    tuned_no_norm = grid_search(products, dev_queries, k, normalize=False)
    tuned = grid_search(products, dev_queries, k, normalize=True)
    tuned_en = grid_search(products, dev_queries, k, normalize=True, stop_words="english")
    return [
        replace(BASELINE_CONFIG, name="V0 baseline"),
        vi,
        replace(vi, name="V2 vi-norm + unigram", ngram_range=(1, 1)),
        replace(vi, name="V3 vi-norm + sublinear-tf", sublinear_tf=True),
        sublinear_en,
        replace(vi, name="V5 vi-norm + fields (equal)", field_weights=EQUAL_WEIGHTS),
        replace(tuned_no_norm, name="V6 fields (tuned, no vi-norm)"),
        replace(tuned, name="V7 vi-norm + fields (tuned)"),
        replace(tuned_en, name="V8 vi-norm + english stop-words + fields (tuned)"),
    ]


def format_weights(config: RecommenderConfig) -> str:
    if config.field_weights is None:
        return "concat"
    return ", ".join(f"{name}={weight:g}" for name, weight in config.field_weights.items())


def render_markdown(report: list[dict], k: int, queries: list[dict]) -> str:
    counts = {split: sum(q["split"] == split for q in queries) for split in SPLITS}
    lines = [
        "# Kết quả thí nghiệm mô hình gợi ý",
        "",
        "Sinh tự động bởi `python -m experiments.run_experiments`; không sửa tay.",
        "",
        f"- Catalog: `data/catalog.csv`; K = {k}.",
        f"- Tập query: `experiments/queries.json` (dev {counts['dev']}, test {counts['test']} query).",
        "- Trọng số trường chỉ được grid search trên dev; test dùng để báo cáo.",
        "- Coverage = số sản phẩm khác nhau xuất hiện trong top-K của mọi query / tổng sản phẩm.",
        "",
    ]
    for split in SPLITS:
        lines += [
            f"## Split {split}",
            "",
            f"| Biến thể | P@{k} | R@{k} | NDCG@{k} | MRR | Coverage | Diversity |",
            "|---|---|---|---|---|---|---|",
        ]
        for entry in report:
            r = entry[split]
            lines.append(
                f"| {entry['name']} | {r['precision']:.3f} | {r['recall']:.3f} | "
                f"{r['ndcg']:.3f} | {r['mrr']:.3f} | {r['coverage']:.1%} | {r['diversity']:.3f} |"
            )
        lines.append("")
    lines += ["## Cấu hình", "", "| Biến thể | Chuẩn hóa VI | Stop-words | n-gram | sublinear TF | Trọng số trường |", "|---|---|---|---|---|---|"]
    for entry in report:
        c = entry["config"]
        lines.append(
            f"| {entry['name']} | {'có' if c.normalize_vietnamese else 'không'} | "
            f"{c.stop_words or 'không'} | {c.ngram_range[0]}-{c.ngram_range[1]} | "
            f"{'có' if c.sublinear_tf else 'không'} | {format_weights(c)} |"
        )
    baseline = report[0]
    best = max(report, key=lambda entry: (entry["dev"]["ndcg"], entry["dev"]["mrr"]))
    lines += ["", f"## Khác biệt theo query (test): {baseline['name']} → {best['name']}", "", f"| Query | NDCG@{k} trước | NDCG@{k} sau |", "|---|---|---|"]
    for before, after in zip(baseline["test"]["per_query"], best["test"]["per_query"]):
        if abs(before["ndcg"] - after["ndcg"]) > 1e-9:
            lines.append(f"| {before['id']} | {before['ndcg']:.3f} | {after['ndcg']:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--no-write", action="store_true", help="Chỉ in kết quả, không ghi file")
    args = parser.parse_args()

    products = load_catalog(CATALOG_PATH)
    queries = load_queries()
    report = []
    for config in build_variants(products, queries, args.k):
        entry = {"name": config.name, "config": config}
        for split in SPLITS:
            entry[split] = evaluate(
                config, products, [q for q in queries if q["split"] == split], args.k
            )
        report.append(entry)

    markdown = render_markdown(report, args.k, queries)
    print(markdown)
    if not args.no_write:
        out_dir = Path(__file__).parent
        (out_dir / "results.md").write_text(markdown, encoding="utf-8")
        serializable = [
            {**{key: value for key, value in entry.items() if key != "config"}, "config": asdict(entry["config"])}
            for entry in report
        ]
        (out_dir / "results.json").write_text(
            json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
