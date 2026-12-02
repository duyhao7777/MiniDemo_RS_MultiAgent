# Kết quả thí nghiệm mô hình gợi ý

Sinh tự động bởi `python -m experiments.run_experiments`; không sửa tay.

- Catalog: `data/catalog.csv`; K = 5.
- Tập query: `experiments/queries.json` (dev 13, test 13 query).
- Trọng số trường chỉ được grid search trên dev; test dùng để báo cáo.
- Coverage = số sản phẩm khác nhau xuất hiện trong top-K của mọi query / tổng sản phẩm.

## Split dev

| Biến thể | P@5 | R@5 | NDCG@5 | MRR | Coverage | Diversity |
|---|---|---|---|---|---|---|
| V0 baseline | 0.477 | 0.910 | 0.920 | 0.962 | 85.7% | 0.928 |
| V1 vi-norm | 0.477 | 0.910 | 0.920 | 0.962 | 85.7% | 0.930 |
| V2 vi-norm + unigram | 0.462 | 0.885 | 0.907 | 0.962 | 85.7% | 0.893 |
| V3 vi-norm + sublinear-tf | 0.492 | 0.936 | 0.931 | 0.962 | 85.7% | 0.934 |
| V4 vi-norm + fields (equal) | 0.492 | 0.942 | 0.937 | 1.000 | 92.9% | 0.875 |
| V5 fields (tuned, no vi-norm) | 0.492 | 0.936 | 0.962 | 1.000 | 92.9% | 0.906 |
| V6 vi-norm + fields (tuned) | 0.492 | 0.936 | 0.962 | 1.000 | 92.9% | 0.909 |

## Split test

| Biến thể | P@5 | R@5 | NDCG@5 | MRR | Coverage | Diversity |
|---|---|---|---|---|---|---|
| V0 baseline | 0.477 | 0.882 | 0.867 | 0.910 | 89.3% | 0.933 |
| V1 vi-norm | 0.477 | 0.888 | 0.919 | 0.962 | 89.3% | 0.936 |
| V2 vi-norm + unigram | 0.446 | 0.837 | 0.894 | 0.949 | 96.4% | 0.900 |
| V3 vi-norm + sublinear-tf | 0.477 | 0.888 | 0.928 | 0.962 | 96.4% | 0.935 |
| V4 vi-norm + fields (equal) | 0.462 | 0.867 | 0.870 | 0.865 | 96.4% | 0.901 |
| V5 fields (tuned, no vi-norm) | 0.431 | 0.815 | 0.865 | 0.923 | 96.4% | 0.916 |
| V6 vi-norm + fields (tuned) | 0.462 | 0.867 | 0.940 | 1.000 | 92.9% | 0.918 |

## Cấu hình

| Biến thể | Chuẩn hóa VI | n-gram | sublinear TF | Trọng số trường |
|---|---|---|---|---|
| V0 baseline | không | 1-2 | không | concat |
| V1 vi-norm | có | 1-2 | không | concat |
| V2 vi-norm + unigram | có | 1-1 | không | concat |
| V3 vi-norm + sublinear-tf | có | 1-2 | có | concat |
| V4 vi-norm + fields (equal) | có | 1-2 | không | title=1, category=1, brand=1, description=1, tags=1 |
| V5 fields (tuned, no vi-norm) | không | 1-2 | không | title=1, category=1, brand=0.5, description=2, tags=2 |
| V6 vi-norm + fields (tuned) | có | 1-2 | không | title=1, category=1, brand=0.5, description=2, tags=2 |

## Khác biệt theo query (test): V0 baseline → V6 vi-norm + fields (tuned)

| Query | NDCG@5 trước | NDCG@5 sau |
|---|---|---|
| q04 | 0.931 | 0.868 |
| q06 | 1.000 | 0.994 |
| q08 | 0.889 | 0.981 |
| q10 | 0.278 | 0.834 |
| q12 | 0.700 | 0.847 |
| s02 | 0.964 | 1.000 |
| s04 | 0.987 | 0.907 |
| m02 | 0.552 | 0.820 |
