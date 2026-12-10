# Hợp đồng agent (thành viên 4 - Cường)

> Nguồn thật: `agents/*.py`. Tài liệu này là hợp đồng giao tiếp để các thành
> viên 1/3/5/6 tích hợp mà không cần đọc hết code.

## 1. Kiểu dữ liệu chung

| Kiểu | Trường | Ghi chú |
|---|---|---|
| `Product` | `product_id, title, category, brand, description, tags, price_vnd, sub_category, rating, review_count` | Ba trường cuối bổ sung từ catalog Amazon; `sub_category` được thêm vào `searchable_text` khi có giá trị |
| `User` | `user_id, source_user_id, interaction_count, avg_rating, preferred_category` | Đọc từ `data/users.csv` qua `load_users()` |
| `UserInteraction` | `user_id, product_id, rating, verified_purchase, timestamp, review_title` | Đọc từ `data/user_interactions.csv` qua `load_interactions()` |
| `UserProfile` | `query_text, seed_product_id, preferred_category` | Do `ProfileAgent` tạo ra |
| `Candidate` | `product, similarity (cosine 0..1)` | Do `CatalogAgent` tạo, đã loại seed |
| `RankedProduct` | `candidate, score` | Do `RankingAgent` tạo theo `RecommenderConfig`; mặc định là `min(1, similarity*0.88 + bonus)` với bonus `0.12` khi khớp `preferred_category` |
| `Recommendation` | `product, score, similarity, explanation` | Trả về UI |
| `EvaluationMetrics` | `catalog_coverage, intra_list_diversity, mean_relevance` | Metric mô tả 1 request, không thay nhãn relevance |
| `RecommendTrace` | `profile_ms, retrieval_ms, ranking_ms, explanation_ms, evaluation_ms, total_ms, num_candidates, num_ranked, extra` | Debug hiệu năng/luồng, mới thêm, không bắt buộc |

## 2. Hợp đồng từng agent

### ProfileAgent.build_profile(seed, preferences, preferred_category) -> UserProfile
- Vào: `seed: Product|None`, `preferences: str`, `preferred_category: str|None`.
- Ra: `UserProfile(query_text = seed.searchable_text + preferences)`.
- Lỗi: `ValueError("Choose a seed product or enter a preference query")` nếu cả hai rỗng.

### CatalogAgent.retrieve(profile, category_filter=None) -> list[Candidate]
- Vào: `UserProfile` và `category_filter: str|None` (được truyền xuống khi `CoordinatorAgent(..., only_preferred_category=True)`).
- Ra: mọi product khác seed (và khớp `category_filter` nếu có), kèm cosine similarity, **chưa sắp xếp**.
- Lỗi: khởi tạo catalog rỗng/trùng `product_id` -> `ValueError`.

### RankingAgent.rank(candidates, profile) -> list[RankedProduct]
- Công thức: `score = min(1.0, similarity * 0.88 + (0.12 nếu khớp preferred_category))`.
- Sắp xếp `(-score, product_id)` để xác định.
- Không raise lỗi mới; list rỗng -> list rỗng.

### ExplanationAgent.explain(candidate, seed, profile=None, query_text="") -> str
- `profile` optional để tương thích ngược (caller cũ truyền 2 args vẫn chạy).
- `query_text` là từ khóa người dùng nhập; nếu khớp nội dung sản phẩm, giải thích liệt kê tối đa 6 từ.
- Thứ tự lý do: cùng danh mục (+ghi chú nếu đúng danh mục ưu tiên) > khớp `preferred_category` > cùng thương hiệu > tag chung (tối đa 3) > từ khóa khớp > fallback theo ngưỡng similarity.
- Luôn trả `str` non-empty, có dấu tiếng Việt.

### EvaluationAgent.evaluate(ranked, catalog_agent) -> EvaluationMetrics
- Giữ nguyên signature cũ. Bên trong gọi `evaluate_with_similarity()`.
- `evaluate_with_similarity(ranked, similarity_fn, total_count)`: `similarity_fn` nhận `(Product, Product)` hoặc `(id1, id2)`; dùng cho test/ablation không cần CatalogAgent.
- Rỗng -> `(0,0,0)`. `K=1` -> diversity `0`. Mọi metric kẹp `[0,1]`.
- **Lưu ý:** `coverage = K / catalog_size` trong 1 request, không phải coverage nhiều user.

### CoordinatorAgent
- `__init__(products, config=DEFAULT_CONFIG)`: nhận cấu hình mô hình của thành viên 3.
- `recommend(seed_product_id, preferences, preferred_category, limit=5, only_preferred_category=False)`: giữ nguyên signature/ValueError cũ (`limit<1`, `Unknown seed product_id`, query rỗng). `_normalize_inputs` chạy trước khi kiểm tra `seed_product_id` (`""` / `"   "` -> `None`, strip khoảng trắng). Khi `only_preferred_category=True` và có `preferred_category`, lọc cứng ngay tại `CatalogAgent.retrieve()`. `preferred_category` lạ **không raise**, ghi vào `trace.extra["unknown_preferred_category"]` và cho bonus = 0.
- `recommend_with_trace(...)`: như `recommend()` + `RecommendTrace`. Dùng để vẽ sơ đồ, đo latency ablation.
- `categories` property: list danh mục để UI validate.

## 3. Luồng phối hợp (đồng bộ, không broker)

```text
UI -> Coordinator._normalize_inputs + validate
    -> Profile.build_profile (timed)
    -> Catalog.retrieve (timed)
    -> Ranking.rank + [:limit] (timed)
    -> Explanation.explain từng item (timed)
    -> Evaluation.evaluate (timed)
    -> (recommendations, metrics[, trace]) -> UI
```

Lỗi `ValueError` fail-fast về UI. `candidates=[]` -> `([], zeros, extra={"empty_candidates": True})`.

## 4. So sánh pipeline agent vs baseline đơn khối

Xem `experiments/run_coordination_ablation.py`:

- **Pipeline:** `CoordinatorAgent(..., config=BASELINE_CONFIG).recommend()` đủ 5 agent (dùng chung cấu hình baseline với hàm đơn khối để tách biệt tác động điều phối).
- **Monolith:** `monolithic_recommend()` 1 hàm: cùng `TfidfVectorizer(1-2gram, strip_accents, lowercase)` + cosine + cùng công thức bonus, nhưng không tách Profile/Ranking/Explanation/Evaluation, không trace.
- **Monolith-no-bonus:** như trên nhưng bỏ `+0.12` để đo tác động của RankingAgent.
- Chạy trên cùng catalog + cùng query mẫu, so thứ tự top-K, NDCG proxy (dùng similarity làm gain), latency.

Kết luận kỳ vọng: pipeline và monolith-có-bonus cho **cùng thứ tự** (chứng minh tách agent không đổi kết quả), monolith-no-bonus lệch khi có `preferred_category`. Tách agent được lợi về trace/test/explanation chứ không tăng điểm ranking.
