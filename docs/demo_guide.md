# Tài liệu giải thích chi tiết Demo — `MiniDemo_RS_MultiAgent` (NOVA Smart Commerce)

Tài liệu này giúp tất cả **6 thành viên trong nhóm** nắm rõ **hệ thống hiện tại đang làm được gì**, **từng file/agent và cơ sở dữ liệu SQLite phối hợp với nhau như thế nào**, **luồng mua sắm TMĐT khép kín với hệ thống gợi ý**, và **cách trình bày khi demo/bảo vệ đồ án**.

---

## 1. Bức tranh tổng thể của hệ thống

`MiniDemo_RS_MultiAgent` (**NOVA Smart Commerce**) là một **website thương mại điện tử mô phỏng tích hợp hệ thống gợi ý Content-based đa-agent** chạy hoàn toàn cục bộ trên CPU:

- **Không gọi LLM / API trả phí bên ngoài:** Mọi bước xử lý ngôn ngữ tự nhiên (rule-based parser tiếng Anh), truy xuất TF-IDF (`scikit-learn`), xếp hạng, sinh giải thích và lưu dữ liệu đều chạy cục bộ bằng Python + SQLite.
- **Dữ liệu thực tế từ Amazon Reviews 2023 (`All_Beauty`):**
  - [`data/catalog.csv`](../data/catalog.csv): **200 sản phẩm** (`P001`–`P200`) kèm ảnh (`image_url`), giá quy đổi VND, rating, lượt đánh giá, thuộc 6 danh mục (`Hair Care`: 51, `Skin Care`: 46, `Makeup`: 31, `Personal Care`: 30, `Nail Care`: 25, `Fragrance`: 17).
  - [`data/users.csv`](../data/users.csv): **52 hồ sơ người dùng ẩn danh** (`U001`–`U052`), mỗi người có tối thiểu 2 giao dịch xác thực.
  - [`data/user_interactions.csv`](../data/user_interactions.csv): **117 lượt mua/đánh giá thực tế** theo thời gian.
  - [`data/demo.db`](../data/demo.db): Database **SQLite cục bộ** được import từ 3 file CSV trên và mở rộng thêm các bảng nghiệp vụ TMĐT (tài khoản, giỏ hàng, đơn hàng, lịch sử tìm kiếm, bình luận đánh giá).

---

## 2. Bản đồ thư mục và vai trò từng file (theo phân công nhóm)

```text
MiniDemo_RS_MultiAgent/
├── app.py                              # [Hiệu] Giao diện TMĐT Streamlit (NOVA Smart Commerce)
├── assets/                             # Ảnh hero banner & ảnh dự phòng khi thiếu image_url
├── agents/                             # Lõi xử lý đa-agent & tầng dữ liệu
│   ├── data.py                         # [Dũng] Đọc CSV -> Product, User, UserInteraction
│   ├── database.py                     # [Dũng] Quản lý SQLite lõi (products, users, user_interactions)
│   ├── store.py                        # [Hiệu] Lưu trữ TMĐT trên SQLite (accounts, cart, orders, reviews, search_history)
│   ├── structured_query.py             # [Hảo/Hoàng] Hợp đồng schema StructuredQuery & PriceConstraints
│   ├── query_parser.py                 # [Hoàng] Parser câu hỏi tiếng Anh -> StructuredQuery + cảnh báo
│   ├── user_history.py                 # [Cường] Lọc tương tác tích cực của từng user (rating >= 4.0)
│   ├── text_processing.py              # Tokenizer tiếng Anh (và normalize_vietnamese giữ cho backward-compat)
│   ├── model_config.py                 # Cấu hình mô hình TF-IDF (BASELINE_CONFIG, DEFAULT_CONFIG)
│   ├── profile_agent.py                # Ghép lịch sử user + từ khóa + sản phẩm gốc -> UserProfile
│   ├── catalog_agent.py                # Vector hóa TF-IDF & truy xuất ứng viên theo cosine + category_filter
│   ├── ranking_agent.py                # Tính điểm xếp hạng (similarity * 0.88 + category_bonus 0.12)
│   ├── explanation_agent.py            # Sinh lý do gợi ý (hỗ trợ cả bản tiếng Anh cho storefront)
│   ├── evaluation_agent.py             # Tính 3 metric mô tả (coverage, diversity, mean relevance)
│   └── coordinator.py                  # [Cường] Điều phối pipeline per-user (`recommend_for_user`) + trace (ms)
├── data/
│   ├── schema.sql                      # [Dũng] Schema SQLite 3 bảng lõi có khóa ngoại
│   └── demo.db                         # Database SQLite dùng khi chạy app
├── docs/                               # Tài liệu kiến trúc, hợp đồng API & hướng dẫn demo
├── experiments/                        # [Hoàng/Cường/Huy] Thí nghiệm offline & đối chứng
│   ├── queries.json                    # 24 query gán nhãn (12 dev, 12 test)
│   ├── metrics.py                      # Precision@K, Recall@K, NDCG@K, MRR
│   ├── run_experiments.py              # So sánh các biến thể TF-IDF
│   ├── eval_interactions.py            # Đánh giá trên lịch sử mua thật (42 users)
│   ├── run_coordination_ablation.py    # So sánh pipeline đa-agent vs hàm đơn khối
│   └── results.md / results.json       # Kết quả thí nghiệm tự động
├── scripts/
│   └── prepare_amazon_dataset.py       # [Dũng] Script stream & làm sạch dữ liệu Amazon
└── tests/                              # [Huy] 107 test case tự động (pytest + AppTest)
```

---

## 3. Luồng hoạt động tổng thể: Mua sắm TMĐT ↔ Hệ thống Gợi ý

### 3.1. Luồng người dùng trên Website (`app.py`)

```text
[1. Trang chủ - Chế độ Khách (Không cần đăng nhập)]
   ├── Thanh tìm kiếm tiếng Anh, Danh mục sản phẩm, Sản phẩm nổi bật (Top rating)
   ├── Khu vực "Recommended for you" (dùng Content-Based theo tìm kiếm gần nhất hoặc món nổi bật)
   └── Xem tất cả sản phẩm (All products) -> Lọc danh mục / từ khóa / sắp xếp
          │
          ▼
[2. Xem chi tiết sản phẩm (Product Detail)]
   ├── Ảnh, giá, số sao, thương hiệu, mô tả đầy đủ, tags, danh sách đánh giá khách hàng
   ├── "Similar products you may like" (CoordinatorAgent gợi ý từ chính sản phẩm đang xem)
   └── Chọn số lượng -> "Add to bag" (lưu vào guest_cart) hoặc "Buy now"
          │
          ▼
[3. Giỏ hàng (Cart)]
   ├── Khách xem số lượng, tăng (+)/giảm (-)/xóa món, xem tổng tiền
   └── Bấm "Sign in to checkout" (nếu chưa đăng nhập) ──► Trang Login / Register
          │
          ▼
[4. Đăng nhập / Đăng ký (Login / Register)]
   ├── Sign in (tài khoản đã tạo) / Register (tạo tài khoản mới vào SQLite) / Quick demo profile (U001..U052)
   ├── Tự động gộp giỏ hàng tạm (guest_cart) vào bảng cart_items của tài khoản trong SQLite
   └── Đưa thẳng tới trang Thanh toán (Checkout) hoặc Trang chủ
          │
          ▼
[5. Đặt hàng & Thanh toán (Checkout)]
   ├── Nhập tên người nhận, SĐT, địa chỉ giao hàng, phương thức thanh toán mô phỏng
   └── Bấm "Place order" -> Ghi vào bảng orders & order_items, xóa cart_items
          │
          ▼
[6. Nhận hàng & Đánh giá (Account & Orders) ──► Vòng lặp khép kín về AI Gợi ý]
   ├── Bấm "Confirm received" (chuyển trạng thái Confirmed -> Delivered)
   ├── Gửi đánh giá (1-5 sao + tiêu đề + bình luận)
   └── Ghi vào `user_interactions` + cập nhật rating sản phẩm -> Lần gợi ý sau tự cập nhật sở thích!
```

### 3.2. Luồng xử lý bên trong lõi Multi-Agent (`QueryParser` → `CoordinatorAgent`)

Khi người dùng tìm kiếm một câu tiếng Anh (ví dụ `"moisturizing shampoo under $20"`):

1. **`QueryParser.parse()` ([agents/query_parser.py](../agents/query_parser.py)):**
   - Nhận câu hỏi tự nhiên tiếng Anh (+ `seed_product_id` nếu bấm *Find similar*).
   - Tách thành `StructuredQuery`: `keywords`, `category`, `product_type`, `constraints` (`min_price`, `max_price` quy đổi sang VND), `seed_product_id`, cùng danh sách cảnh báo (`warnings`) nếu câu hỏi có phần không hiểu hoặc dùng tiếng Việt (`unsupported_language`).
2. **`CoordinatorAgent.recommend_for_user()` ([agents/coordinator.py](../agents/coordinator.py)):**
   - **Tách lịch sử cá nhân (No Cross-User Leak):** Chỉ đọc `interactions` của đúng `user_id` hiện tại từ `data/demo.db` (nếu là Khách thì `interactions = []`). Giữ các món có `rating >= 4.0` làm tín hiệu tích cực; nếu user chưa có tương tác tích cực thì dùng truy vấn/sản phẩm gốc làm fallback.
   - **`ProfileAgent`:** Ghép lịch sử tích cực của user + `query.keywords` + thông tin sản phẩm gốc (`seed`).
   - **`CatalogAgent`:** Vector hóa truy vấn bằng TF-IDF đã fit sẵn, loại bỏ những sản phẩm user đã từng tương tác (`seen_ids`), áp dụng lọc cứng danh mục (nếu bật) và lọc khoảng giá/loại sản phẩm (`_apply_constraints`).
   - **`RankingAgent`:** Chấm điểm `score = min(1.0, similarity * 0.88 + bonus)` (`bonus = 0.12` nếu khớp danh mục ưu tiên).
   - **`ExplanationAgent`:** Tạo câu giải thích lý do bằng tiếng Anh (`explain_for_user` / `display_explanation`) cho giao diện storefront.
   - **`EvaluationAgent`:** Tính `catalog_coverage`, `intra_list_diversity`, `mean_relevance` trên danh sách kết quả trả về.

---

## 4. Giải thích chi tiết từng bảng trong Database (`data/demo.db`)

Để khớp với hợp đồng nhóm trong [README.md](../README.md) mà vẫn hỗ trợ đầy đủ luồng TMĐT, database chia làm 2 lớp:

### Lớp 1 — 3 bảng lõi ([data/schema.sql](../data/schema.sql), do Dũng phụ trách)
1. **`products`:** Lưu 200 sản phẩm (`product_id`, `title`, `category`, `sub_category`, `brand`, `description`, `tags`, `price_vnd`, `rating`, `review_count`, `image_url`).
2. **`users`:** Lưu hồ sơ người dùng (`user_id`, `source_user_id`, `interaction_count`, `avg_rating`, `preferred_category`).
3. **`user_interactions`:** Lưu lịch sử mua/đánh giá (`interaction_id`, `user_id`, `product_id`, `rating`, `verified_purchase`, `timestamp`, `review_title`). Đây là nguồn dữ liệu mà `CoordinatorAgent` đọc để cá nhân hóa gợi ý.

### Lớp 2 — 6 bảng mở rộng cho TMĐT ([agents/store.py](../agents/store.py))
4. **`store_accounts`:** Lưu `username`, `display_name`, `password_hash` (băm `pbkdf2_hmac` + salt) cho các tài khoản đăng ký mới, nối khóa ngoại sang `users(user_id)`.
5. **`cart_items`:** Lưu giỏ hàng bền vững của user đã đăng nhập (`user_id`, `product_id`, `quantity`).
6. **`orders` & `order_items`:** Lưu thông tin giao hàng, phương thức thanh toán, tổng tiền, trạng thái (`Confirmed` → `Delivered`) và từng sản phẩm trong đơn.
7. **`search_history`:** Lưu các lượt tìm kiếm của user đã đăng nhập để hiển thị trong trang Account và gợi ý lại trên Home.
8. **`review_comments`:** Lưu phần bình luận chi tiết gắn với `interaction_id` khi user đánh giá đơn hàng đã nhận.

> **Lưu ý:** Tất cả các bảng mở rộng đều dùng `ON DELETE CASCADE`, nên lệnh `import_csv_to_db()` của Dũng và các bài test của Huy vẫn chạy lặp lại an toàn 100%.

---

## 5. Giải thích các chỉ số đánh giá & kỹ thuật

### 5.1. Chỉ số trên giao diện (Online Proxy Metrics)
Hiển thị trong mục **Technical evaluation** của trang kết quả tìm kiếm:
- **Catalog coverage:** $\frac{\text{Số sản phẩm trả về}}{200}$ — tỷ lệ danh mục được phủ trong lượt gợi ý đó.
- **Intra-list diversity:** $1 - \text{mean}(\text{cosine\_sim}(p_i, p_j))$ giữa các cặp sản phẩm trong kết quả. Càng gần `1.0` danh sách càng đa dạng, ít lặp nội dung.
- **Mean relevance:** Độ tương đồng cosine TF-IDF trung bình giữa truy vấn và các sản phẩm gợi ý (thường nằm trong `0.15 – 0.45` trên văn bản ngắn).

### 5.2. Kết quả thực nghiệm offline (`experiments/`)
1. **So sánh biến thể mô hình ([experiments/run_experiments.py](../experiments/run_experiments.py), $K=5$ trên 24 query `dev/test`):**
   - `V0 baseline`: Dev `NDCG@5 = 0.752`, Test `NDCG@5 = 0.697`, `MRR = 0.875`.
   - **`DEFAULT_CONFIG` (`sublinear_tf=True` + `stop_words="english"`):** Dev `NDCG@5 = 0.853`, Test **`NDCG@5 = 0.772`**, **`MRR = 0.917`**.
2. **Đánh giá trên lịch sử mua thật ([experiments/eval_interactions.py](../experiments/eval_interactions.py), 42 users, $K=10$):**
   - `V0 baseline`: `HitRate@10 = 0.143`, `NDCG@10 = 0.086`.
   - `fields-weighted`: `HitRate@10 = 0.190`, `NDCG@10 = 0.093`.
   - *(Giải thích khi bảo vệ: người mua mỹ phẩm thường mua các món **khác loại trong cùng ngành hàng**, nên đánh giá trên lịch sử mua có `HitRate` thấp hơn so với truy vấn tìm kiếm trực tiếp — đây là đặc trưng của Content-based thuần so với Collaborative Filtering.)*
3. **Ablation điều phối ([experiments/run_coordination_ablation.py](../experiments/run_coordination_ablation.py)):**
   - Pipeline đa-agent và hàm đơn khối khớp thứ tự **4/4 query (100%)** khi dùng cùng công thức TF-IDF.

---

## 6. Bộ lệnh chạy & Kịch bản trình bày cho nhóm

### Các lệnh PowerShell chuẩn

```powershell
# 1. Chạy website TMĐT demo (NOVA Smart Commerce)
.\.venv\Scripts\streamlit.exe run app.py

# 2. Chạy toàn bộ 107 bài kiểm thử tự động (Logic + SQLite + Parser + UI AppTest)
.\.venv\Scripts\python.exe -m pytest -v

# 3. Chạy đánh giá lịch sử mua thật
.\.venv\Scripts\python.exe -m experiments.eval_interactions --k 10

# 4. Chạy đối chứng kiến trúc đa-agent vs đơn khối
.\.venv\Scripts\python.exe -m experiments.run_coordination_ablation

# 5. Chạy lại toàn bộ thí nghiệm so sánh cấu hình TF-IDF
.\.venv\Scripts\python.exe -m experiments.run_experiments
```

### Kịch bản 6 bước trình diễn trước hội đồng
1. **Truy cập chế độ Khách:** Mở web vào thẳng Trang chủ — chứng minh người chưa đăng nhập vẫn xem được sản phẩm nổi bật, danh mục, phần **Recommended for you**, lọc ở **All products** và tìm kiếm `"moisturizing shampoo"`.
2. **Xem chi tiết & Gợi ý tương tự:** Bấm **View details** trên 1 sản phẩm bất kỳ để hiện mô tả đầy đủ, đánh giá khách hàng và mục **Similar products you may like**. Thêm sản phẩm vào giỏ hàng (`Cart · 1`).
3. **Kiểm tra yêu cầu đăng nhập khi thanh toán:** Vào **Cart**, tăng/giảm số lượng, bấm **Sign in to checkout** → hệ thống chuyển sang **Login / Register**.
4. **Đăng ký / Đăng nhập & Giữ nguyên giỏ hàng:** Tạo tài khoản mới ở tab **Register** (hoặc chọn hồ sơ có sẵn ở **Quick demo profile**) → giỏ hàng tạm tự động gộp vào SQLite và chuyển thẳng sang **Checkout**.
5. **Đặt hàng & Đánh giá khép kín:** Nhập thông tin giao hàng → **Place order** → vào **Account & Orders**, bấm **Confirm received** rồi gửi đánh giá 5 sao + bình luận → mở lại **View details** của sản phẩm đó để thấy rating và bình luận mới đã được lưu.
6. **Đăng xuất & Chốt số liệu:** Bấm **Sign out** để quay về chế độ Khách; mở terminal cho thấy `107/107 pytest passed` và bảng kết quả `experiments/results.md`.
