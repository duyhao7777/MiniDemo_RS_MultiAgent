# Tài liệu giải thích chi tiết Demo — `MiniDemo_RS_MultiAgent`

Tài liệu này giúp tất cả thành viên trong nhóm nắm rõ **hệ thống đang làm được gì**, **từng file/agent chạy như thế nào bên dưới**, **ý nghĩa các con số thực nghiệm**, và **cách trình bày khi demo/bảo vệ đồ án**.

---

## 1. Bức tranh tổng thể của hệ thống

`MiniDemo_RS_MultiAgent` là một **hệ thống gợi ý sản phẩm dựa trên nội dung (Content-based Recommendation System)** được tổ chức theo kiến trúc **nhiều agent chuyên trách chạy cục bộ, đồng bộ và xác định (deterministic)**:

- **Không gọi LLM / API ngoài:** Mọi phép tính đều chạy trên CPU bằng `scikit-learn` (`TfidfVectorizer`), `scipy.sparse` và Python thuần. Cùng một đầu vào luôn cho ra cùng một kết quả và có thể lặp lại 100%.
- **Dữ liệu thực tế đã làm sạch:** Trích xuất từ bộ **Amazon Reviews 2023 (`All_Beauty`)** qua [`scripts/prepare_amazon_dataset.py`](../scripts/prepare_amazon_dataset.py), gồm:
  - [`data/catalog.csv`](../data/catalog.csv): **200 sản phẩm** (`P001`–`P200`) thuộc 6 danh mục (`Hair Care`: 51, `Skin Care`: 46, `Makeup`: 31, `Personal Care`: 30, `Nail Care`: 25, `Fragrance`: 17).
  - [`data/users.csv`](../data/users.csv): **52 hồ sơ người dùng ẩn danh** (`U001`–`U052`), mỗi người có ít nhất 2 giao dịch xác thực (`verified_purchase=True`).
  - [`data/user_interactions.csv`](../data/user_interactions.csv): **117 lượt mua/đánh giá thực tế** theo thời gian.

---

## 2. Bản đồ thư mục và vai trò từng file

```text
MiniDemo_RS_MultiAgent/
├── app.py                              # Giao diện web Streamlit
├── agents/                             # Lõi xử lý đa-agent
│   ├── data.py                         # Đọc CSV -> Product, User, UserInteraction
│   ├── text_processing.py              # Chuẩn hóa văn bản (bỏ dấu, đ -> d, tách ký tự)
│   ├── model_config.py                 # Cấu hình mô hình (BASELINE_CONFIG, DEFAULT_CONFIG)
│   ├── profile_agent.py                # Tạo truy vấn đầu vào (UserProfile)
│   ├── catalog_agent.py                # Vector hóa TF-IDF & truy xuất ứng viên
│   ├── ranking_agent.py                # Tính điểm xếp hạng & cộng điểm danh mục
│   ├── explanation_agent.py            # Sinh lý do gợi ý bằng tiếng Việt
│   ├── evaluation_agent.py             # Tính 3 metric mô tả trên danh sách top-K
│   └── coordinator.py                  # Điều phối toàn bộ pipeline + đo trace (ms)
├── data/                               # Dữ liệu CSV & tài liệu nguồn gốc
├── docs/                               # Tài liệu kiến trúc, hợp đồng API & hướng dẫn demo
├── experiments/                        # Thí nghiệm offline & đối chứng kiến trúc
│   ├── queries.json                    # 24 query gán nhãn (12 dev, 12 test)
│   ├── metrics.py                      # Precision@K, Recall@K, NDCG@K, MRR
│   ├── run_experiments.py              # Chạy so sánh 9 biến thể & grid search trên dev
│   ├── eval_interactions.py            # Đánh giá dựa trên lịch sử mua thật (42 users)
│   ├── run_coordination_ablation.py    # So sánh pipeline 5 agent vs hàm đơn khối
│   └── results.md / results.json       # Kết quả thí nghiệm tự động sinh ra
├── scripts/
│   └── prepare_amazon_dataset.py       # Script stream & làm sạch dữ liệu từ Hugging Face
└── tests/                              # 39 test case tự động (pytest + Streamlit AppTest)
```

---

## 3. Luồng chạy chi tiết của một lượt gợi ý (từ UI xuống Agent)

Giả sử người dùng đăng nhập vào tài khoản **`U003`**, nhập từ khóa **`"mascara"`** (hoặc chọn 1 sản phẩm gốc), bật ưu tiên danh mục **`"Makeup"`**, chọn `K = 5` và bấm **"Tìm gợi ý"**. Pipeline chạy qua 7 bước tuần tự như sau:

```text
Người dùng (app.py)
   │
   ▼
1. CoordinatorAgent.recommend_with_trace(...)
   │  - Chuẩn hóa input ("" / "   " -> None) và kiểm tra hợp lệ (limit >= 1, seed tồn tại)
   ▼
2. ProfileAgent.build_profile(...)
   │  - Ghép nội dung sản phẩm gốc (nếu có) + từ khóa người dùng -> UserProfile
   ▼
3. CatalogAgent.retrieve(profile, category_filter=...)
   │  - Vector hóa truy vấn bằng TF-IDF đã fit sẵn trên 200 sản phẩm
   │  - Tính cosine similarity với từng sản phẩm, loại bỏ sản phẩm gốc
   │  - Nếu bật "Chỉ hiển thị đúng danh mục đã chọn", lọc luôn theo category_filter
   ▼
4. RankingAgent.rank(candidates, profile)
   │  - Tính score = min(1.0, similarity * 0.88 + bonus) với bonus = 0.12 nếu khớp danh mục
   │  - Sắp xếp giảm dần theo score (hòa thì xếp theo product_id) rồi cắt [:limit]
   ▼
5. ExplanationAgent.explain(candidate, seed, profile, query_text)
   │  - Sinh câu giải thích tiếng Việt dễ hiểu cho từng sản phẩm trong Top-K
   ▼
6. EvaluationAgent.evaluate(ranked, catalog_agent)
   │  - Tính catalog_coverage, intra_list_diversity, mean_relevance cho danh sách Top-K
   ▼
7. Trả kết quả (recommendations, metrics, trace) về app.py để vẽ card & bảng chỉ số
```

> **Lưu ý về mặt kiến trúc:** Các agent ở đây là các **module Python chuyên trách chạy đồng bộ** giao tiếp qua hàm gọi trực tiếp và `dataclass(frozen=True)`, **không phải agent tự trị dùng LLM**. Cách thiết kế này giúp hệ thống nhẹ, chạy dưới vài mili-giây cho mỗi request, dễ kiểm thử từng thành phần và không tốn chi phí gọi mô hình ngoài.

---

## 4. Giải thích kỹ thuật bên trong từng thành phần

### 4.1. Chuẩn hóa văn bản & TF-IDF (`text_processing.py`, `model_config.py`, `catalog_agent.py`)

1. **Chuẩn hóa văn bản (`normalize_vietnamese`):**
   - Chuyển về chữ thường, đổi `đ`/`Đ` → `d` (khắc phục điểm yếu của `strip_accents="unicode"` trong `scikit-learn` vốn không biến đổi chữ `đ`), loại bỏ dấu thanh qua phân rã `NFKD`, và thay dấu câu/gạch nối (`nail-care`) thành khoảng trắng.
2. **Mã hóa TF-IDF & Độ tương đồng Cosine:**
   - Khi khởi tạo `CatalogAgent`, toàn bộ 200 sản phẩm được vector hóa một lần trong RAM (và cache lại trên Streamlit bằng `@st.cache_resource` để không phải fit lại mỗi lần bấm nút).
   - Hệ thống hỗ trợ 2 chế độ cấu hình qua `RecommenderConfig`:
     - **`BASELINE_CONFIG`:** 1 `TfidfVectorizer` trên văn bản ghép (`title + category + sub_category + brand + description + tags`), `ngram_range=(1, 2)`.
     - **`DEFAULT_CONFIG` (`vi-norm+sublinear-tf+en-stopwords`):** Bật `normalize_vietnamese=True`, `sublinear_tf=True` (dùng $1 + \ln(\text{tf})$ để giảm ảnh hưởng khi mô tả sản phẩm Amazon lặp đi lặp lại cùng một từ tiếp thị), và `stop_words="english"` (loại bỏ các từ nối tiếng Anh ít mang nghĩa phân biệt như *the, and, for, with*).
     - **Chế độ theo trường (`field_weights`):** Cho phép tạo `TfidfVectorizer` riêng cho 5 trường (`title`, `category`, `brand`, `description`, `tags`), nhân mỗi block với $\sqrt{w_i}$, ghép ngang rồi chuẩn hóa L2.

### 4.2. Xếp hạng (`ranking_agent.py`)

Với mỗi sản phẩm ứng viên có độ tương đồng cosine là $s \in [0, 1]$:

$$\text{score} = \min\Big(1.0,\; s \times 0.88 + \text{bonus}\Big)$$

- Nếu người dùng chọn `preferred_category` và sản phẩm thuộc đúng danh mục đó: $\text{bonus} = 0.12$. Ngược lại: $\text{bonus} = 0.0$.
- Vì trọng số là `0.88 + 0.12 = 1.0`, điểm xếp hạng cuối cùng luôn nằm gọn trong đoạn $[0, 1]$.
- **Hai chế độ lọc trên UI:**
  - *Chỉ ưu tiên xếp hạng (mặc định):* Cộng `+0.12` cho danh mục ưa thích, nhưng các món cực kỳ khớp từ khóa ở danh mục khác vẫn có cơ hội xuất hiện.
  - *Bật "Chỉ hiển thị đúng danh mục đã chọn":* Truyền `only_preferred_category=True` vào `CoordinatorAgent`, lọc ngay tại `CatalogAgent.retrieve()` trước khi rank, giải thích và đánh giá.

### 4.3. Giải thích (`explanation_agent.py`)

`ExplanationAgent.explain()` tạo câu tiếng Việt tự nhiên bằng cách kiểm tra các tín hiệu khớp trực tiếp theo thứ tự:
1. **Cùng danh mục** với sản phẩm gốc (và ghi chú thêm nếu trùng danh mục người dùng ưu tiên).
2. **Khớp danh mục ưu tiên** (khi không có sản phẩm gốc hoặc khác danh mục với sản phẩm gốc).
3. **Cùng thương hiệu** với sản phẩm gốc.
4. **Chung chủ đề (tags)** (tối đa 3 tag).
5. **Khớp từ khóa truy vấn** của người dùng trong thông tin sản phẩm (tối đa 6 từ).
6. **Fallback theo ngưỡng similarity:** Nếu không có yếu tố rời rạc nào ở trên trùng khớp, hệ thống đọc độ tương đồng cosine để trả về mức độ (*"rất gần"*, *"có liên quan"*, *"có một số điểm tương đồng"* hoặc *"Gợi ý khám phá thêm..."*).

### 4.4. Đánh giá trực tuyến trên UI (`evaluation_agent.py`)

Trong mỗi lượt tìm kiếm, `EvaluationAgent` tính 3 chỉ số mô tả cho danh sách Top-$K$ vừa trả về:
- **Catalog coverage** = $\frac{\text{Số sản phẩm khác nhau được gợi ý}}{200}$ (ví dụ $K=5$ trên 200 sản phẩm là $2.5\%$).
- **Intra-list diversity** = $1 - \text{mean}(\text{cosine\_sim}(p_i, p_j))$ với mọi cặp sản phẩm $(p_i, p_j)$ trong Top-$K$. Càng gần `1.0` nghĩa là các món gợi ý càng đa dạng, ít bị trùng lặp nội dung. *(Nếu $K=1$, diversity quy ước bằng `0.0`.)*
- **Mean relevance** = trung bình `similarity` giữa truy vấn và $K$ sản phẩm được chọn. Với văn bản ngắn dùng TF-IDF, giá trị phổ biến thường nằm trong khoảng `0.15 – 0.45`.

> **Điểm cần phân biệt khi trình bày:** 3 chỉ số trên là **proxy metrics** tính ngay trên 1 request (vì lúc người dùng gõ tự do chưa có nhãn đúng/sai), **không thay thế** cho đánh giá offline (`Precision@K`, `Recall@K`, `NDCG@K`, `MRR`) ở mục 6.

---

## 5. Cách sử dụng giao diện demo (`app.py`)

1. **Màn hình đăng nhập tài khoản dữ liệu:**
   - Chọn một trong **52 tài khoản thật** (`U001`–`U052`) từ `data/users.csv`. Bạn có thể click vào ô chọn và gõ trực tiếp mã (ví dụ `U003`) để lọc nhanh.
   - Bấm **Tiếp tục**: hệ thống tự ghi nhận `active_user` và đặt sẵn **Ưu tiên danh mục khi xếp hạng** bằng danh mục người dùng đó hay mua nhất (`preferred_category`).
2. **Xem lịch sử mua hàng:**
   - Ở đầu trang chính có mục **Lịch sử sản phẩm đã mua / đánh giá của `U...`**. Mở ra để xem sản phẩm user từng mua, số sao, tiêu đề review và bấm **"Chọn làm gốc"** để gợi ý tiếp từ lịch sử đó.
3. **Tìm kiếm & Tinh chỉnh bộ lọc:**
   - Chọn **Sản phẩm bạn quan tâm** (seed), nhập **Từ khóa hoặc sở thích** (tiếng Anh để khớp tối đa với catalog `All_Beauty`), hoặc kết hợp cả hai.
   - Ở thanh bên trái (sidebar): điều chỉnh ưu tiên danh mục, bật/tắt lọc cứng danh mục, kéo thanh **Số sản phẩm gợi ý** (`1`–`10`), hoặc đổi **Phiên bản mô hình** giữa bản mới và bản baseline để so sánh trực tiếp.
4. **Đọc kết quả & khám phá nối tiếp:**
   - Tab **Kết quả gợi ý:** hiển thị 2 cột các card sản phẩm gồm huy hiệu Top `#`, giá (hiển thị *"Chưa niêm yết giá"* nếu dữ liệu Amazon gốc không có giá), điểm rating, mô tả, câu giải thích, các tag khớp (màu xanh) và nút **"Chọn làm sản phẩm gốc"** để duyệt liên hoàn từ món này sang món khác.
   - Tab **Đánh giá & cấu hình mô hình:** hiển thị 3 metric và bảng tham số đang chạy.
   - Cuối trang có bảng **Xem danh sách catalog (200 sản phẩm)** để tra cứu nhanh toàn bộ dữ liệu.

---

## 6. Kết quả thực nghiệm & Kiểm thử hiện có

### 6.1. So sánh biến thể mô hình (`experiments/run_experiments.py`)
Chạy trên 200 sản phẩm `All_Beauty` và 24 query gán nhãn phân cấp `0/1/2` (12 `dev` để chọn cấu hình, 12 `test` để báo cáo, $K=5$):

| Biến thể | Dev NDCG@5 | Test P@5 | Test R@5 | Test NDCG@5 | Test MRR |
|---|---:|---:|---:|---:|---:|
| `V0 baseline` (TF-IDF ghép) | 0.752 | 0.400 | 0.562 | 0.697 | 0.875 |
| `V2 + unigram` | 0.720 | 0.417 | 0.583 | 0.713 | 0.892 |
| `V3 + sublinear TF` | 0.823 | 0.433 | 0.604 | 0.719 | 0.896 |
| **`V4 + chuẩn hóa + sublinear TF + English stop-words`** *(mặc định)* | **0.853** | **0.467** | **0.646** | **0.772** | **0.917** |
| `V7 + chuẩn hóa + trọng số trường (tuned)` | 0.775 | 0.367 | 0.514 | 0.639 | 0.833 |

**Ý nghĩa rút ra cho báo cáo:** Trên mô tả sản phẩm thương mại điện tử tiếng Anh thực tế (nhiều từ lặp lại và từ nối tiếp thị), `sublinear_tf=True` kết hợp `stop_words="english"` giúp tăng `Test NDCG@5` từ `0.697` lên **`0.772`** và `MRR` lên **`0.917`**. Trong khi đó, tách TF-IDF theo từng trường làm giảm khớp chéo giữa `title` và `description` trên tập query tìm kiếm.

### 6.2. Đánh giá trên lịch sử mua thật (`experiments/eval_interactions.py`)
Lấy 42 người dùng có lịch sử mua tích cực (`rating >= 4.0`) ở lượt sau, dùng món đầu tiên làm seed và kiểm tra Top-10:

| Biến thể | HitRate@10 | Recall@10 | NDCG@10 | MRR |
|---|---:|---:|---:|---:|
| `V0 baseline` | 0.143 | 0.143 | 0.086 | 0.069 |
| `DEFAULT_CONFIG` (`sublinear-tf + en-stopwords`) | 0.071 | 0.071 | 0.071 | 0.071 |
| `fields-weighted` (`title=3, category=1, brand=0, desc=2, tags=1`) | 0.190 | 0.163 | 0.093 | 0.076 |

**Cách giải thích trung thực nếu được hỏi:** Một người mua sản phẩm làm đẹp trên thực tế thường mua các món *khác loại nhưng cùng ngành hàng* (ví dụ mua sữa rửa mặt rồi mua bông tẩy trang hoặc son môi), chứ ít khi mua lại món gần giống hệt về mặt từ ngữ. Vì vậy cấu hình thiên về khớp từ khóa hẹp (`sublinear + en-sw`) đạt điểm rất cao khi tìm sản phẩm cùng công dụng (`queries.json`), còn cấu hình tăng trọng số `category`/`tags` mở rộng gợi ý theo ngành hàng tốt hơn trên lịch sử mua (`eval_interactions`). Đây cũng là động lực để mở rộng sang **Collaborative Filtering / Hybrid** ở bước tiếp theo.

### 6.3. Đối chứng đa-agent vs đơn khối (`experiments/run_coordination_ablation.py`)
Khi dùng cùng công thức TF-IDF (`BASELINE_CONFIG`), pipeline 5 agent và hàm đơn khối `monolithic_recommend()` cho **thứ tự Top-5 giống nhau 100% (4/4 query)**, đồng thời tách riêng `Coordinator` có thể đo latency từng stage và tách `Explanation`/`Evaluation` độc lập để test.

### 6.4. Kiểm thử tự động (`tests/`)
Bộ kiểm thử gồm **39 test case** (đều pass), bao phủ:
- Tải và kiểm tra ràng buộc 3 file CSV (`test_data.py`).
- Pipeline, chuẩn hóa input rỗng, lọc cứng danh mục, trace (`test_coordinator.py`).
- Chuẩn hóa tiếng Việt, cấu hình hợp lệ/lỗi, trọng số ranking, hồi quy trên tập `test` (`test_model.py`).
- Giải thích tiếng Việt & metric đa dạng/độ phủ (`test_explanation.py`, `test_evaluation.py`, `test_recommendations.py`).
- Luồng giao diện Streamlit end-to-end bằng `AppTest`: đăng nhập `U003` → tự chọn danh mục → tìm kiếm → lọc danh mục (`test_app.py`).

---

## 7. Bộ lệnh chạy nhanh & Kịch bản trình bày demo

### Lệnh chạy trên Windows PowerShell

```powershell
# 1. Mở giao diện demo Streamlit
.\.venv\Scripts\streamlit.exe run app.py

# 2. Chạy toàn bộ 39 kiểm thử tự động
.\.venv\Scripts\python.exe -m pytest -v

# 3. Chạy đánh giá trên lịch sử mua thật (42 users)
.\.venv\Scripts\python.exe -m experiments.eval_interactions --k 10

# 4. Chạy đối chứng pipeline đa-agent vs đơn khối
.\.venv\Scripts\python.exe -m experiments.run_coordination_ablation

# 5. Chạy lại toàn bộ thí nghiệm 9 biến thể (~1.5 phút)
.\.venv\Scripts\python.exe -m experiments.run_experiments
```

### Kịch bản 5 bước gợi ý khi trình bày trước hội đồng
1. **Giới thiệu bài toán & kiến trúc:** Hệ thống Content-based điều phối qua 6 agent chạy cục bộ trên 200 sản phẩm, 52 user thật từ Amazon `All_Beauty`.
2. **Đăng nhập tài khoản thật (`U003`):** Chỉ ra hồ sơ tự động nhận diện danh mục ưa thích `Makeup` và mở phần lịch sử mua hàng (`P190`, `P062`) để chọn 1 sản phẩm làm gốc.
3. **Thử truy vấn & giải thích:** Nhập `"moisturizing hair shampoo"` (hoặc `"mascara"`), chỉ vào câu giải thích tiếng Việt, tag badge màu xanh và bảng metric ở tab bên cạnh.
4. **Minh họa 2 chế độ danh mục & đổi mô hình:** Bật/tắt *"Chỉ hiển thị đúng danh mục đã chọn"* và đổi sang `Baseline` để thấy sự khác biệt về thứ hạng/độ liên quan.
5. **Show kết quả kiểm chứng định lượng:** Mở terminal hoặc `experiments/results.md` cho thấy `39/39 pytest passed`, `NDCG@5` tăng từ `0.697` lên `0.772`, và ablation `4/4` khớp giữa multi-agent và monolith.
