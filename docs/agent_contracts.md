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
| `StructuredQuery` | `keywords, category, product_type, constraints, seed_product_id` | Output parser Hoàng → input Coordinator; thiếu thì `None`/rỗng, không bịa |
| `PriceConstraints` | `min_price, max_price` | VND integer khớp `Product.price_vnd`; `None` = không chặn |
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

### CoordinatorAgent.recommend_for_user(user_id, query, interactions=None, limit=5, only_in_category=False) -> (recommendations, metrics, trace)
- Vào: `user_id: str`, `query: StructuredQuery`, `interactions: list[UserInteraction] | None`, `limit`, cờ lọc cứng.
- Ra: **3-tuple** `(list[Recommendation], EvaluationMetrics, RecommendTrace)`; khác `recommend()` chỉ 2-tuple.
- Luồng: validate → lọc interaction **đúng user + rating >= `POSITIVE_RATING_THRESHOLD`** → build profile (history + keywords + seed) → retrieval TF-IDF → loại sản phẩm user đã tương tác → hard filter giá/`product_type` → ranking → `explain_en()` → metrics.
- Fallback: không có positive history → `trace.extra["history_fallback"] = True`, profile chỉ từ keywords/seed.
- Không raise cho category lạ: ghi `trace.extra["unknown_category"]`; bonus = 0.
- `trace.extra` hiện có: `user_id`, `positive_count`, `history_fallback`, `unknown_category`, `price_filtered`, `product_type_filtered`, `empty_candidates`.
- Lỗi: `limit < 1`; `seed_product_id` lạ; không có history/keywords/seed.

### ProfileAgent.build_profile_for_user(query, seed, history_text="") -> UserProfile
- Ghép `history_text + query.keywords`, rồi thêm `seed.searchable_text` nếu chưa có.
- TODO: thứ tự/trọng số history vs keywords vs seed chưa chốt (đang cộng chuỗi đều).
- Lỗi: `ValueError` nếu cả ba rỗng.

### ExplanationAgent.explain_en(candidate, seed, profile=None, query_text="") -> str
- Bản tiếng Anh của `explain()`; lý do theo thứ tự: cùng category → đúng category ưu tiên → cùng brand → tag chung → keyword khớp → fallback similarity.
- `ExplanationAgent(config)` dùng đúng `RecommenderConfig.stop_words` của pipeline (Coordinator truyền config vào), nên không cite từ mà TF-IDF đã loại.
- Chỉ cite `query.keywords`, không cite history/seed; TODO chốt với parser/UI.
- `app.py` hiện vẫn gọi `explain()` tiếng Việt; chuyển sang `explain_en()` là việc tích hợp UI.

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

Luồng per-user (mục tiêu của quyết định 5 trong README):

```text
UI {user_id, message, top_k} -> parser -> StructuredQuery
    -> Coordinator.recommend_for_user(user_id, query)
    -> history filter (chỉ user này, rating >= ngưỡng)
    -> Profile.build_profile_for_user(history + keywords + seed)
    -> Catalog.retrieve + hard filter (category/giá/product_type)
    -> Ranking.rank + [:limit]
    -> Explanation.explain_en từng item
    -> Evaluation.evaluate
    -> (recommendations, metrics, trace) -> UI
```

## 4. So sánh pipeline agent vs baseline đơn khối

Xem `experiments/run_coordination_ablation.py`:

- **Pipeline:** `CoordinatorAgent(..., config=BASELINE_CONFIG).recommend()` đủ 5 agent (dùng chung cấu hình baseline với hàm đơn khối để tách biệt tác động điều phối).
- **Monolith:** `monolithic_recommend()` 1 hàm: cùng `TfidfVectorizer(1-2gram, strip_accents, lowercase)` + cosine + cùng công thức bonus, nhưng không tách Profile/Ranking/Explanation/Evaluation, không trace.
- **Monolith-no-bonus:** như trên nhưng bỏ `+0.12` để đo tác động của RankingAgent.
- Chạy trên cùng catalog + cùng query mẫu, so thứ tự top-K, NDCG proxy (dùng similarity làm gain), latency.

Kết luận kỳ vọng: pipeline và monolith-có-bonus cho **cùng thứ tự** (chứng minh tách agent không đổi kết quả), monolith-no-bonus lệch khi có `preferred_category`. Tách agent được lợi về trace/test/explanation chứ không tăng điểm ranking.

## 5. TODO hợp đồng cần chốt (review phần Cường)

| Owner | Cần chốt | Ảnh hưởng |
|---|---|---|
| Hảo | Duyệt `StructuredQuery` + `PriceConstraints` là contract parser→Coordinator; chốt return 3-tuple của `recommend_for_user`; chốt chính sách loại item đã tương tác (tất cả vs chỉ positive); category lạ flag-only; giá 0 pass filter; thứ tự/trọng số history-keywords-seed | Chặn Hoàng code parser, Hiệu nối UI, Huy viết test tích hợp |
| Hoàng | Tên/kiểu field parser trả về (`keywords` là string, `category` đúng label catalog, `seed_product_id` là ID hợp lệ); đơn vị `min_price`/`max_price` là VND khớp `Product.price_vnd`; cách báo "không hiểu câu hỏi" (chưa có field status/confidence) | Nếu lệch, query hợp lệ có thể thành rỗng hoặc lọc sai |
| Dũng | Hàm `load_interactions_for_user(user_id)` từ SQLite thay cho truyền `list` tay; cột `product_type` riêng; khóa ngoại để interaction không trỏ sản phẩm thiếu | Bỏ hard-code CSV trong Coordinator/test; thay heuristic substring |
| Hiệu | UI gọi `recommend_for_user` (3-tuple) thay `recommend`; hiển thị `explain_en()`; trạng thái 0 kết quả sau lọc cứng; copy lỗi `ValueError` | Nối chat + login `user_id` vào Coordinator |
| Huy | Ngưỡng `rating >= 4.0`; fallback; recency + dedupe interaction; có yêu cầu `verified_purchase`; test no-leak trực tiếp trên profile; coverage denominator sau khi loại item | Chốt hành vi cá nhân hóa trước demo |

> Các TODO trong code dùng đúng owner tương ứng: `TODO(Hao)`, `TODO(Hoang)`, `TODO(Dung)`, `TODO(Hieu)`, `TODO(Huy)`. `grep -rn "TODO(" agents tests` để xem toàn bộ.
