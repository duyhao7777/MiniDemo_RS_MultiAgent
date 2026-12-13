# Cuong — Coordinator per-user & English explanations

> Ghi chú của Cường: những gì đã làm trong phần Coordinator + giải thích,
> dùng thuật toán/kỹ thuật gì, và foundation đằng sau để nắm khi demo/bảo vệ.

## 1. Đã làm gì (files)

| File | Việc |
|---|---|
| `agents/structured_query.py` (mới) | `StructuredQuery(keywords, category, product_type, constraints, seed_product_id)` + `from_dict()`. Đây là output của parser Hoàng → input của Coordinator. Field thiếu để `None`/rỗng, không bịa. |
| `agents/user_history.py` (mới) | `POSITIVE_RATING_THRESHOLD = 4.0`, `positive_interactions_for_user()` (lọc đúng 1 user + đúng ngưỡng), `history_profile_text()` (ghép text lịch sử). |
| `agents/profile_agent.py` | Thêm `build_profile_for_user(query, seed, history_text)`: nối `history + keywords + seed` thành 1 query text. History rỗng → fallback chỉ dùng query/seed. Cả 3 rỗng → `ValueError`. |
| `agents/coordinator.py` | Thêm `recommend_for_user(user_id, query, interactions, limit, only_in_category)`: validate → lọc history → build profile → retrieval → lọc giá/loại → ranking → giải thích English → metrics + trace. API cũ giữ nguyên để UI Hiệu không vỡ. |
| `agents/explanation_agent.py` | Thêm `explain_en()` tiếng Anh (giữ `explain()` TV cũ cho tương thích). Tokenize ASCII + bỏ stop-words, không dùng `normalize_vietnamese`. |
| `tests/test_coordinator_user.py` | 3 test per-user: no-leak, fallback, English. Đã bỏ `skip`, chạy xanh. |

Chạy kiểm thử (không gồm `test_app.py` vì máy này chưa cài streamlit):

```powershell
python -m pytest --ignore=tests/test_app.py -q
# 41 passed
```

## 2. Luồng `recommend_for_user` (6 bước)

```text
(user_id, StructuredQuery, interactions)
  1. Lọc history: chỉ giữ item của user_id và rating >= 4.0
  2. Build profile: history_text + keywords + seed_text (+fallback)
  3. Retrieval: TF-IDF cosine qua CatalogAgent (+lọc cứng category/giá/loại)
  4. Ranking: score = similarity * 0.88 + 0.12 nếu khớp category
  5. Explanation: explain_en() cho từng item
  6. Evaluation: coverage / diversity / mean relevance + RecommendTrace
```

Quy ước quan trọng: **loại trừ sản phẩm user đã tương tác** khỏi gợi ý
(không gợi ý món đã mua), và **giá 0 (không niêm yết) luôn qua được lọc giá**
vì không có thông tin giá — coi như unknown thay vì loại oan.

## 3. Thuật toán & kỹ thuật

### 3.1. Content-based filtering (lọc theo nội dung)
Hệ thống **không** so sánh user với user khác (đó là collaborative filtering).
Mỗi user có một **profile vector** dựng từ chính lịch sử của họ; sản phẩm nào
gần vector đó nhất thì được gợi ý. Vì vậy rò history chéo là lỗi nghiêm trọng —
`positive_interactions_for_user()` luôn lọc `item.user_id == user_id` trước mọi
thứ khác.

### 3.2. TF-IDF (Term Frequency – Inverse Document Frequency)
Mỗi sản phẩm và mỗi query được biến thành vector số qua `TfidfVectorizer`
(1–2 gram, `sublinear_tf=True`, `stop_words="english"`):

- **TF (term frequency):** từ xuất hiện nhiều trong 1 văn bản → trọng số cao.
  `sublinear_tf` dùng `1 + log(tf)` thay vì `tf` thô, để mô tả marketing lặp từ
  ("moisturizing moisturizing...") không lấn át mọi thứ khác.
- **IDF (inverse document frequency):** `log(N / df)` — từ hiếm trong catalog
  (ví dụ tên brand) có trọng số cao hơn từ phổ biến ("cream", "skin").
- **Stop-words:** ~318 từ English phổ biến ("the", "for", "and"...) bị loại ngay
  từ đầu, vừa giảm nhiễu vừa giảm chiều vector.
- **Bigram (1–2 gram):** giữ cụm 2 từ ("dry hair", "eau de toilette") nên khớp
  cụm chính xác hơn khớp từng từ rời.

### 3.3. Cosine similarity
Độ tương đồng giữa query vector **q** và product vector **d**:

```text
cos(q, d) = (q · d) / (|q| * |d|),  phạm vi [0, 1]
```

`CatalogAgent` chuẩn hóa L2 mọi vector nên tích vô hướng chính là cosine.
`retrieve()` tính cosine của query với **cả 200 sản phẩm** (catalog nhỏ nên
brute-force là đủ, không cần index ANN như Faiss), loại seed, rồi trả kèm score.

### 3.4. Ranking = similarity + category bonus
`RankingAgent` không sắp lại bằng mô hình khác, chỉ hiệu chỉnh điểm:

```text
score = min(1.0, similarity * 0.88 + (0.12 nếu khớp preferred_category))
```

`+0.12` là ưu tiên mềm (soft boost), không phải lọc cứng — đúng quyết định 7.
Lọc cứng chỉ khi UI bật chế độ "chỉ trong danh mục" (`only_in_category=True`).

### 3.5. Positive threshold + fallback
- `rating >= 4.0` là tín hiệu thích (quy ước nhóm, Huy đánh giá lại).
- Có positive → profile chứa `history_text` (tối đa 5 món gần nhất).
- Không có positive → `trace.extra["history_fallback"] = True`, profile chỉ từ
  `keywords/seed` hiện tại. Nhờ đó user mới vẫn có gợi ý.

### 3.6. Hard filters (sau retrieval, trước ranking)
- **Giá:** `min_price/max_price` từ parser; giá 0 luôn qua.
- **Loại sản phẩm (`product_type`):** catalog chưa có cột riêng (sub_category toàn
  là "All Beauty" vô dụng) nên tạm match substring vào `title/tags/sub_category`.
  Ghi số lượng bị lọc vào `trace.extra["price_filtered" / "product_type_filtered"]`
  để debug. Khi Dũng chốt cột mới thì thay đúng 1 hàm `_apply_constraints()`.

### 3.7. Evaluation metrics (mô tả 1 request, không phải offline ranking)
- **Coverage** = `len(recs) / catalog_size` — 1 request phủ bao nhiêu catalog.
- **Intra-list diversity** = `1 − cosine TB giữa các cặp recs` — gần 1 là đa dạng.
- **Mean relevance** = cosine TB giữa query và recs — TF-IDF văn bản ngắn thường
  chỉ 0.15–0.40, đó là bình thường.
- Offline P@K/R@K/NDCG/MRR vẫn nằm ở `experiments/`, không đụng tới.

## 4. Vì sao English-only, bỏ chuẩn hóa Việt
Quyết định 1 của nhóm: catalog là tiếng Anh (Amazon All_Beauty), UI tiếng Anh.
`normalize_vietnamese` (`đ→d`, bỏ dấu) chỉ còn nghĩa khi mở rộng catalog đa ngữ —
giữ hàm cho test cũ nhưng **pipeline mới không gọi nó**: `explain_en()` tokenize
bằng regex ASCII `[a-z0-9]+` và skip stop-words English để lý do "Matched
keywords" không bao giờ nêu từ mà TF-IDF đã loại.

## 5. Giới hạn & việc còn lại (ngoài phần Cường)

- `interactions` hiện truyền tay dạng `list`; khi Dũng xong SQLite thì đổi sang
  query DB theo `user_id` — logic lọc đã nằm gọn 1 chỗ nên đổi dễ.
- `product_type` đang heuristic; chờ Hoàng/Dũng chốt schema catalog.
- `history_profile_text` ghép tối đa 5 món dạng `searchable_text` nguyên văn;
  muốn cân history/keywords/seed theo trọng số thì làm ở `ProfileAgent`.

### 5.1. TODO cần chốt với nhóm (đã đánh dấu trong code)

| Owner | Việc cần chốt | File đánh dấu |
|---|---|---|
| Hảo | Duyệt schema `StructuredQuery`; return 3-tuple; chính sách loại item đã tương tác; category lạ flag-only; giá 0 pass; thứ tự/trọng số profile | `structured_query.py`, `coordinator.py`, `profile_agent.py`, `user_history.py` |
| Hoàng | Field/kiểu parser trả về; `category` đúng label catalog; giá là VND; cách báo "không hiểu"; `product_type` cột riêng | `structured_query.py`, `coordinator.py`, `explanation_agent.py` |
| Dũng | `load_interactions_for_user(user_id)` từ SQLite; cột `product_type`; khóa ngoại interaction→product | `coordinator.py`, `user_history.py` |
| Hiệu | Nối UI với `recommend_for_user` (3-tuple); dùng `explain_en()`; trạng thái 0 kết quả khi lọc cứng; copy lỗi | `coordinator.py`, `profile_agent.py`, `explanation_agent.py` |
| Huy | Ngưỡng 4.0, fallback, recency/dedupe/verified; test no-leak trên profile; coverage denominator | `user_history.py`, `tests/test_coordinator_user.py` |

Bảng contract đầy đủ: `docs/agent_contracts.md` mục 5. Tìm nhanh toàn bộ điểm
cần liên hệ:

```bash
grep -rn "TODO(" agents tests
```
