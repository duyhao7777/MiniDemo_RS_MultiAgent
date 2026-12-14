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
| V1 unigram | 0.483 | 0.708 | 0.720 | 0.812 | 23.0% | 0.839 |
| V2 sublinear-tf | 0.550 | 0.792 | 0.823 | 0.896 | 23.0% | 0.936 |
| V3 english stop-words | 0.517 | 0.743 | 0.758 | 0.819 | 23.5% | 0.899 |
| V4 sublinear-tf + english stop-words | 0.583 | 0.840 | 0.853 | 0.896 | 24.0% | 0.933 |
| V5 fields (equal) | 0.350 | 0.507 | 0.541 | 0.632 | 21.0% | 0.750 |
| V6 fields (tuned) | 0.517 | 0.750 | 0.775 | 0.840 | 24.5% | 0.818 |
| V7 english stop-words + fields (tuned) | 0.533 | 0.771 | 0.784 | 0.840 | 23.5% | 0.816 |

## Split test

| Biến thể | P@5 | R@5 | NDCG@5 | MRR | Coverage | Diversity |
|---|---|---|---|---|---|---|
| V0 baseline | 0.400 | 0.562 | 0.697 | 0.875 | 26.5% | 0.931 |
| V1 unigram | 0.417 | 0.583 | 0.713 | 0.892 | 25.0% | 0.871 |
| V2 sublinear-tf | 0.433 | 0.604 | 0.719 | 0.896 | 27.5% | 0.959 |
| V3 english stop-words | 0.433 | 0.604 | 0.723 | 0.917 | 26.0% | 0.929 |
| V4 sublinear-tf + english stop-words | 0.467 | 0.646 | 0.772 | 0.917 | 26.5% | 0.956 |
| V5 fields (equal) | 0.250 | 0.361 | 0.470 | 0.667 | 22.0% | 0.767 |
| V6 fields (tuned) | 0.367 | 0.514 | 0.639 | 0.833 | 25.5% | 0.825 |
| V7 english stop-words + fields (tuned) | 0.367 | 0.514 | 0.629 | 0.833 | 25.5% | 0.825 |

## Cấu hình

| Biến thể | Stop-words | n-gram | sublinear TF | Trọng số trường |
|---|---|---|---|---|
| V0 baseline | không | 1-2 | không | concat |
| V1 unigram | không | 1-1 | không | concat |
| V2 sublinear-tf | không | 1-2 | có | concat |
| V3 english stop-words | english | 1-2 | không | concat |
| V4 sublinear-tf + english stop-words | english | 1-2 | có | concat |
| V5 fields (equal) | không | 1-2 | không | title=1, category=1, brand=1, description=1, tags=1 |
| V6 fields (tuned) | không | 1-2 | không | title=3, category=1, brand=0, description=2, tags=1 |
| V7 english stop-words + fields (tuned) | english | 1-2 | không | title=3, category=1, brand=0, description=2, tags=1 |

## Khác biệt theo query (test): V0 baseline → V4 sublinear-tf + english stop-words

| Query | NDCG@5 trước | NDCG@5 sau |
|---|---|---|
| q02 | 0.830 | 0.610 |
| q06 | 0.834 | 0.907 |
| q10 | 0.583 | 0.657 |
| q12 | 0.583 | 0.804 |
| q16 | 0.847 | 0.820 |
| s02 | 0.000 | 0.547 |
| m02 | 0.589 | 0.823 |
