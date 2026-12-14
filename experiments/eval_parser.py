"""Đo độ chính xác QueryParser theo từng trường trên bộ câu hỏi tiếng Anh mẫu.

Chạy:  python -m experiments.eval_parser

Đọc `experiments/parser_queries.json`; mỗi case chỉ chấm các trường có trong
`expected`. In bảng accuracy theo trường và danh sách case sai (nếu có).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from agents import QueryParser, load_catalog

ROOT = Path(__file__).resolve().parents[1]
CASES_PATH = Path(__file__).with_name("parser_queries.json")


def flatten(result) -> dict:
    data = result.to_dict()
    query = data["query"]
    return {
        "status": data["status"],
        "reason": data["reason"],
        "keywords": query["keywords"],
        "category": query["category"],
        "product_type": query["product_type"],
        "seed_product_id": query["seed_product_id"],
        **query["constraints"],
    }


def main() -> None:
    parser = QueryParser(load_catalog(ROOT / "data" / "catalog.csv"))
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))["cases"]
    correct: dict[str, int] = defaultdict(int)
    total: dict[str, int] = defaultdict(int)
    failures = []
    for case in cases:
        actual = flatten(parser.parse(case["message"]))
        for key, expected in case["expected"].items():
            total[key] += 1
            if actual[key] == expected:
                correct[key] += 1
            else:
                failures.append((case["id"], case["message"], key, expected, actual[key]))

    print(f"# QueryParser trên {len(cases)} câu hỏi mẫu\n")
    print("| Trường | Đúng / Tổng | Accuracy |")
    print("|---|---|---|")
    for key in sorted(total):
        print(f"| {key} | {correct[key]}/{total[key]} | {correct[key] / total[key]:.1%} |")
    if failures:
        print("\n## Case sai\n")
        for case_id, message, key, expected, got in failures:
            print(f"- {case_id} `{message}`: {key} kỳ vọng {expected!r}, nhận {got!r}")


if __name__ == "__main__":
    main()
