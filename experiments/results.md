# Kết quả thí nghiệm mô hình gợi ý

Sinh tự động bởi `python -m experiments.run_experiments`; không sửa tay.

- Catalog: `data/catalog.csv`; K = 5.
- Tập query: `experiments/queries.json` (dev 12, test 12 query).
- Trọng số trường chỉ được grid search trên dev; test dùng để báo cáo.
- Coverage = số sản phẩm khác nhau xuất hiện trong top-K của mọi query / tổng sản phẩm.

## Split dev

| Biến thể | P@5 | R@5 | NDCG@5 | MRR | Coverage | Diversity |
|---|---|---|---|---|---|---|
| V0 baseline | 0.517 | 0.750 | 0.752 | 0.808 | 23.5% | 0.905 |
| V1 vi-norm | 0.517 | 0.750 | 0.752 | 0.808 | 23.5% | 0.905 |
| V2 vi-norm + unigram | 0.483 | 0.708 | 0.720 | 0.812 | 23.0% | 0.839 |
| V3 vi-norm + sublinear-tf | 0.550 | 0.792 | 0.823 | 0.896 | 23.0% | 0.936 |
| V4 vi-norm + sublinear-tf + english stop-words | 0.583 | 0.840 | 0.853 | 0.896 | 24.0% | 0.933 |
| V5 vi-norm + fields (equal) | 0.350 | 0.507 | 0.541 | 0.632 | 21.0% | 0.750 |
| V6 fields (tuned, no vi-norm) | 0.517 | 0.750 | 0.775 | 0.840 | 24.5% | 0.818 |
| V7 vi-norm + fields (tuned) | 0.517 | 0.750 | 0.775 | 0.840 | 24.5% | 0.818 |
| V8 vi-norm + english stop-words + fields (tuned) | 0.533 | 0.771 | 0.784 | 0.840 | 23.5% | 0.816 |

## Split test

| Biến thể | P@5 | R@5 | NDCG@5 | MRR | Coverage | Diversity |
|---|---|---|---|---|---|---|
| V0 baseline | 0.400 | 0.562 | 0.697 | 0.875 | 26.5% | 0.931 |
| V1 vi-norm | 0.400 | 0.562 | 0.697 | 0.875 | 26.5% | 0.931 |
| V2 vi-norm + unigram | 0.417 | 0.583 | 0.713 | 0.892 | 25.0% | 0.871 |
| V3 vi-norm + sublinear-tf | 0.433 | 0.604 | 0.719 | 0.896 | 27.5% | 0.959 |
| V4 vi-norm + sublinear-tf + english stop-words | 0.467 | 0.646 | 0.772 | 0.917 | 26.5% | 0.956 |
| V5 vi-norm + fields (equal) | 0.250 | 0.361 | 0.470 | 0.667 | 22.0% | 0.767 |
| V6 fields (tuned, no vi-norm) | 0.367 | 0.514 | 0.639 | 0.833 | 25.5% | 0.825 |
| V7 vi-norm + fields (tuned) | 0.367 | 0.514 | 0.639 | 0.833 | 25.5% | 0.825 |
| V8 vi-norm + english stop-words + fields (tuned) | 0.367 | 0.514 | 0.629 | 0.833 | 25.5% | 0.825 |

## Cấu hình

| Biến thể | Chuẩn hóa VI | Stop-words | n-gram | sublinear TF | Trọng số trường |
|---|---|---|---|---|---|
| V0 baseline | không | không | 1-2 | không | concat |
| V1 vi-norm | có | không | 1-2 | không | concat |
| V2 vi-norm + unigram | có | không | 1-1 | không | concat |
| V3 vi-norm + sublinear-tf | có | không | 1-2 | có | concat |
| V4 vi-norm + sublinear-tf + english stop-words | có | english | 1-2 | có | concat |
| V5 vi-norm + fields (equal) | có | không | 1-2 | không | title=1, category=1, brand=1, description=1, tags=1 |
| V6 fields (tuned, no vi-norm) | không | không | 1-2 | không | title=3, category=1, brand=0, description=2, tags=1 |
| V7 vi-norm + fields (tuned) | có | không | 1-2 | không | title=3, category=1, brand=0, description=2, tags=1 |
| V8 vi-norm + english stop-words + fields (tuned) | có | english | 1-2 | không | title=3, category=1, brand=0, description=2, tags=1 |

## Khác biệt theo query (test): V0 baseline → V4 vi-norm + sublinear-tf + english stop-words

| Query | NDCG@5 trước | NDCG@5 sau |
|---|---|---|
| q02 | 0.830 | 0.610 |
| q06 | 0.834 | 0.907 |
| q10 | 0.583 | 0.657 |
| q12 | 0.583 | 0.804 |
| q16 | 0.847 | 0.820 |
| s02 | 0.000 | 0.547 |
| m02 | 0.589 | 0.823 |
