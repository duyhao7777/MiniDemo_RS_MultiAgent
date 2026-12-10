# MiniDemo RS MultiAgent

Demo nhỏ cho đồ án tốt nghiệp: hệ thống gợi ý sản phẩm content-based, phối hợp bằng các agent Python chạy cục bộ. Ứng dụng không gọi LLM hay gửi dữ liệu người dùng ra bên ngoài.

## Cài đặt và chạy

Yêu cầu Python 3.10 trở lên.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Mở địa chỉ Streamlit hiện trong terminal. Chọn sản phẩm mẫu hoặc nhập sở thích, tùy chọn danh mục và số lượng, sau đó bấm **Gợi ý sản phẩm**. Để chạy kiểm thử:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

## Cách hoạt động

1. **Profile Agent** tạo truy vấn từ sản phẩm nguồn và sở thích.
2. **Catalog Agent** chuẩn hóa văn bản (bỏ dấu, kể cả `đ` → `d`), mã hóa bằng TF-IDF (unigram + bigram; `DEFAULT_CONFIG` bật `sublinear_tf=True` và `stop_words="english"` cho dữ liệu `All_Beauty`, đồng thời vẫn hỗ trợ tách trọng số theo từng trường trong `RecommenderConfig`) và tính cosine similarity để tìm ứng viên.
3. **Ranking Agent** xếp hạng theo độ tương đồng; danh mục ưu tiên được cộng điểm nhẹ.
4. **Explanation Agent** tạo lý do từ danh mục/thương hiệu/tag/từ khóa chung hoặc độ tương đồng.
5. **Evaluation Agent** tính coverage, độ đa dạng nội tại và độ liên quan trung bình của danh sách hiện tại.
6. **Coordinator Agent** chuẩn hóa input, điều phối các agent (hỗ trợ lọc cứng `only_preferred_category`), loại sản phẩm nguồn và trả kết quả cho giao diện.

Đây là các agent chuyên môn nhẹ, xác định và có thể lặp lại; không phải LLM tự trị. TF-IDF được fit trên catalog nhỏ khi ứng dụng khởi tạo, không cần tải mô hình hay dịch vụ bên ngoài.

```text
Lựa chọn người dùng
        |
        v
Coordinator -> Profile -> Catalog retrieval -> Ranking
                                              |      \
                                              v       v
                                         Explanation Evaluation
                                              \       /
                                               Streamlit
```

Chi tiết thành phần, luồng dữ liệu, hạn chế và sơ đồ: [docs/architecture.md](docs/architecture.md).

## Phân vai nhóm 6 thành viên

Prototype ban đầu đã có thể chạy. Phân công dưới đây tập trung vào việc kiểm chứng, cải thiện và chuẩn bị đồ án; mỗi thành viên nên tạo nhánh riêng, trao đổi hợp đồng giao tiếp trước khi tích hợp và gửi pull request thay vì sửa trực tiếp `main`.

| Thành viên | Đọc trước | Việc tiếp theo | Đầu ra dự kiến | Phụ thuộc |
|---|---|---|---|---|
| **1. Trưởng nhóm / nghiên cứu** | README này; [docs/architecture.md](docs/architecture.md) | Chốt câu hỏi nghiên cứu, phạm vi, tiêu chí thành công và lịch tích hợp. Thống nhất schema catalog và giao diện giữa các agent trước khi chia phần triển khai. | Kế hoạch nghiên cứu, tiêu chí nghiệm thu, lịch làm việc và hợp đồng dữ liệu/API. | Không; bắt đầu ngay. |
| **2. Dữ liệu & danh mục-Dũng** | [data/catalog.csv](data/catalog.csv); [data/README.md](data/README.md) | Dùng catalog tổng hợp hiện tại làm baseline. Tìm và xác minh giấy phép một bộ dữ liệu thương mại điện tử thực nếu cần; làm sạch/chuyển đổi sau khi thành viên 1 chốt schema. Không đưa dữ liệu chưa rõ nguồn hoặc giấy phép vào repo. | Nguồn và giấy phép được ghi rõ, data dictionary, script xử lý và phiên bản dữ liệu tuân thủ giấy phép. | Cần schema/phạm vi của thành viên 1. |
| **3. Mô hình gợi ý-Hoàng** | [agents/profile_agent.py](agents/profile_agent.py); [agents/catalog_agent.py](agents/catalog_agent.py); [agents/ranking_agent.py](agents/ranking_agent.py) | Đo kết quả baseline hiện tại. Thử chuẩn hóa tiếng Việt và điều chỉnh cách kết hợp title/tag/category; so sánh từng biến thể trên cùng tập query/dữ liệu, không chỉ chỉnh điểm thủ công. | Thay đổi mô hình có kiểm thử, cấu hình thí nghiệm và bảng so sánh với baseline. | Cần schema của thành viên 1 và dữ liệu ổn định từ thành viên 2. |
| **4. Điều phối agent & giải thích-Cường** | [agents/coordinator.py](agents/coordinator.py); [agents/explanation_agent.py](agents/explanation_agent.py); [agents/evaluation_agent.py](agents/evaluation_agent.py) | Định nghĩa đầu vào/đầu ra của từng agent; kiểm tra lỗi và luồng phối hợp. So sánh pipeline agent theo vai trò hiện tại với một baseline đơn khối. Hiện các agent là module chuyên trách chạy xác định, không phải LLM tự trị. | Hợp đồng agent, sơ đồ luồng cập nhật, kiểm thử tích hợp và kết quả so sánh/ablation. | Cần thiết kế của thành viên 1 và phối hợp với thành viên 3. |
| **5. Giao diện & kiểm chứng trải nghiệm-Hiệu** | [app.py](app.py) | Chạy demo, ghi nhận các điểm khó hiểu; cải thiện luồng chọn sản phẩm, lọc và trình bày giải thích. Nếu thử với người dùng, chỉ thu phản hồi tự nguyện, tránh ghi thông tin cá nhân. | UI đã tích hợp với API thống nhất, kịch bản demo và tổng hợp phản hồi không định danh (nếu có). | Cần hợp đồng của thành viên 1 và đầu ra ổn định từ thành viên 3–4. |
| **6. Đánh giá, QA & báo cáo-Huy** | [tests/test_recommendations.py](tests/test_recommendations.py); mục [Dữ liệu và đánh giá](#dữ-liệu-và-đánh-giá) | Xây dựng tập query–relevance có nhãn; đánh giá Precision/Recall/NDCG@K cùng coverage/diversity; chạy kiểm thử hồi quy và tổng hợp kết quả. Ghi rõ phương pháp, giới hạn và cách tái lập. | Tập đánh giá có nguồn, script/bảng metric tái lập, báo cáo kết quả và CI xanh. | Cần dữ liệu của thành viên 2, mô hình/pipeline của thành viên 3–4; kiểm thử UI phối hợp thành viên 5. |

### Thứ tự làm tiếp theo

1. Cả nhóm cài và chạy demo; chạy `python -m pytest` để xác nhận baseline chung.
2. Thành viên 1 chốt câu hỏi nghiên cứu, schema và tiêu chí nghiệm thu. Trong lúc đó, thành viên 2 kiểm tra nguồn dữ liệu và giấy phép; giữ catalog mẫu làm baseline.
3. Sau khi thống nhất schema, thành viên 3 và 4 phát triển mô hình/điều phối song song, cùng thành viên 6 thiết kế tập đánh giá phù hợp.
4. Thành viên 5 tích hợp giao diện với API đã thống nhất; thành viên 6 chạy đánh giá và kiểm thử toàn hệ thống.
5. Tích hợp qua pull request theo từng phần; chạy toàn bộ test, cập nhật tài liệu và chốt số liệu cho báo cáo/luận văn.

## Mô hình gợi ý: thí nghiệm và kết quả (thành viên 3)

Cấu hình mô hình nằm ở [agents/model_config.py](agents/model_config.py) (`RecommenderConfig`): `BASELINE_CONFIG` là mô hình ban đầu, `DEFAULT_CONFIG` (`vi-norm+sublinear-tf+en-stopwords`) là biến thể tốt nhất được chọn trên split `dev` của bộ Amazon `All_Beauty` và đang dùng trong ứng dụng. Chuẩn hóa văn bản ở [agents/text_processing.py](agents/text_processing.py).

Chạy lại thí nghiệm so sánh cấu hình (khoảng 1.5 phút) và đánh giá trên lịch sử mua thật:

```powershell
python -m experiments.run_experiments
python -m experiments.eval_interactions --k 10
python -m experiments.run_coordination_ablation
```

Script `run_experiments` đánh giá mọi biến thể trên [data/catalog.csv](data/catalog.csv) (200 sản phẩm Amazon `All_Beauty`) và [experiments/queries.json](experiments/queries.json) (24 query: tự do tiếng Anh, theo sản phẩm seed và kết hợp; nhãn phân cấp 0/1/2). Trọng số trường chỉ được grid search trên split **dev** (12 query); split **test** (12 query) dùng để báo cáo. Kết quả đầy đủ: [experiments/results.md](experiments/results.md).

Kết quả trên split test (12 query, K = 5):

| Biến thể | P@5 | R@5 | NDCG@5 | MRR |
|---|---|---|---|---|
| V0 baseline (TF-IDF văn bản ghép) | 0.400 | 0.562 | 0.697 | 0.875 |
| V2 + chuẩn hóa + unigram | 0.417 | 0.583 | 0.713 | 0.892 |
| V3 + chuẩn hóa + sublinear TF | 0.433 | 0.604 | 0.719 | 0.896 |
| **V4 + chuẩn hóa + sublinear TF + English stop-words** (mặc định) | **0.467** | **0.646** | **0.772** | **0.917** |
| V7 + chuẩn hóa + trọng số trường tối ưu trên dev | 0.367 | 0.514 | 0.639 | 0.833 |

Đánh giá bổ sung trên lịch sử tương tác thực tế [data/user_interactions.csv](data/user_interactions.csv) (42 người dùng có tương tác tích cực `rating >= 4.0`, dùng sản phẩm đầu làm seed, K = 10):

| Biến thể | HitRate@10 | Recall@10 | NDCG@10 | MRR |
|---|---|---|---|---|
| V0 baseline | 0.143 | 0.143 | 0.086 | 0.069 |
| `DEFAULT_CONFIG` (`sublinear-tf` + `en-stopwords`) | 0.071 | 0.071 | 0.071 | 0.071 |
| `fields-weighted` (`title=3, category=1, brand=0, description=2, tags=1`) | 0.190 | 0.163 | 0.093 | 0.076 |

Nhận xét:

- Trên catalog tiếng Anh dài/nhiều từ marketing của Amazon `All_Beauty`, kết hợp `sublinear_tf=True` (giảm độ lệch do lặp từ trong mô tả) và `stop_words="english"` giúp **V4** vượt trội trên cả tập `dev` (`NDCG@5 = 0.853`) lẫn `test` (`NDCG@5 = 0.772`, `MRR = 0.917`).
- Ngược lại, tách riêng TF-IDF theo từng trường lại làm giảm điểm khớp query ngữ nghĩa trên bộ `All_Beauty` (vì từ khóa có thể nằm ở `title` của sản phẩm này nhưng nằm ở `description` của sản phẩm khác), tuy nhiên lại tăng `HitRate@10` khi dự đoán các món khác loại cùng danh mục trong `user_interactions.csv`.
- Hàm `normalize_vietnamese` (đổi `đ` → `d`, bỏ dấu) vẫn được giữ và kiểm thử độc lập trên fixture tiếng Việt trong `tests/test_model.py` để đảm bảo khả năng xử lý tiếng Việt nếu mở rộng catalog đa ngôn ngữ.

`tests/test_model.py` kiểm tra chuẩn hóa tiếng Việt, cấu hình, trọng số ranking, các metric và kiểm thử hồi quy: mô hình mặc định không được kém baseline trên split test.

## Dữ liệu và đánh giá

Dữ liệu hiện tại gồm **200 sản phẩm** ([data/catalog.csv](data/catalog.csv)), **52 hồ sơ người dùng ẩn danh** ([data/users.csv](data/users.csv)) và **117 lượt tương tác xác thực** ([data/user_interactions.csv](data/user_interactions.csv)), được trích xuất và làm sạch từ tập dữ liệu công khai **Amazon Reviews 2023 (`All_Beauty`)** qua [scripts/prepare_amazon_dataset.py](scripts/prepare_amazon_dataset.py) cho mục đích nghiên cứu học thuật; chi tiết nguồn gốc và schema xem [data/README.md](data/README.md). Mã nguồn phát hành theo MIT: [LICENSE](LICENSE).

Các metric hiển thị trên giao diện không thay thế đánh giá ranking offline:

- **Catalog coverage**: số sản phẩm được gợi ý / tổng số sản phẩm.
- **Intra-list diversity**: 1 - cosine similarity trung bình giữa các cặp sản phẩm được gợi ý.
- **Mean relevance**: cosine similarity trung bình giữa truy vấn người dùng và sản phẩm được xếp hạng.

Đánh giá Precision@K, Recall@K, NDCG@K và MRR được thực hiện offline thông qua `experiments/run_experiments.py` và `experiments/eval_interactions.py`.

## Kiểm tra

GitHub Actions chạy pytest trên Python 3.10 và 3.12 khi push/pull request. Bộ kiểm thử gồm 39 test case bao gồm điều phối (`CoordinatorAgent`), tải dữ liệu (`Catalog`, `Users`, `UserInteractions`), chuẩn hóa tiếng Việt, mô hình/metric xếp hạng, giải thích, và kiểm thử luồng giao diện Streamlit (`AppTest`).

