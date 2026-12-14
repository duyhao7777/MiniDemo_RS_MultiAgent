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

0. **Query Parser** ([agents/query_parser.py](agents/query_parser.py)) chuyển câu hỏi tiếng Anh thành `StructuredQuery` (`keywords`, `category`, `product_type`, `constraints` giá VND, `seed_product_id`) và báo trạng thái `ok` / `partial` / `not_understood`. Chi tiết: [docs/query_parser.md](docs/query_parser.md).
1. **Profile Agent** tạo truy vấn từ sản phẩm nguồn và sở thích.
2. **Catalog Agent** mã hóa văn bản tiếng Anh bằng TF-IDF (unigram + bigram; `DEFAULT_CONFIG` bật `sublinear_tf=True` và `stop_words="english"` cho dữ liệu `All_Beauty`, đồng thời vẫn hỗ trợ tách trọng số theo từng trường trong `RecommenderConfig`) và tính cosine similarity để tìm ứng viên.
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

## Quyết định triển khai đã chốt

Các quy ước dưới đây là phạm vi chung để cả nhóm triển khai và tích hợp:

1. **Toàn bộ giao diện dùng tiếng Anh; dữ liệu sản phẩm cũng giữ nguyên tiếng Anh** như catalog nguồn. Bản demo đầu tiên nhận câu hỏi tự nhiên bằng tiếng Anh. Hoàng chuyển câu hỏi thành truy vấn có cấu trúc tương ứng với các trường trong catalog. Không thêm bước chuẩn hóa dấu tiếng Việt kiểu `đ → d` hoặc bỏ dấu trong TF-IDF; hỗ trợ truy vấn tiếng Việt nằm ngoài phạm vi bản demo này.
2. **Phương pháp chỉ là content-based filtering**: nội dung sản phẩm và lịch sử của đúng user đang chọn được dùng để tạo hồ sơ sở thích. Không so sánh user với user khác và không dùng lịch sử user khác để xếp hạng.
3. **Lịch sử được dùng nội bộ, không hiển thị thành danh sách trên giao diện.** Với dữ liệu rating hiện có, tương tác có rating `>= 4.0` được xem là tín hiệu tích cực ban đầu; nếu user chưa có tương tác tích cực thì dùng truy vấn hiện tại/sản phẩm nguồn làm fallback. Huy đánh giá ngưỡng và fallback bằng dữ liệu hiện có.
4. **Database demo dùng SQLite cục bộ**, có thể tạo lại từ script import. Ba bảng nghiệp vụ tối thiểu: `products`, `users`, `user_interactions`; khóa ngoại nối interaction với user và product. Giữ các ID ẩn danh hiện có, không lưu mật khẩu hoặc tuyên bố đây là xác thực tài khoản thật. Đăng nhập trong demo là chọn hồ sơ user. Chat chỉ giữ trong phiên Streamlit; chưa lưu nội dung hội thoại.
5. **Luồng thống nhất:** UI gửi `{user_id, message, top_k}` → parser của Hoàng trả truy vấn có cấu trúc → Coordinator của Cường lấy lịch sử riêng của `user_id`, tạo profile và gọi retrieval/ranking content-based → Explanation Agent trả lý do → UI hiển thị thẻ sản phẩm. Query schema tối thiểu gồm `keywords`, `category`, `product_type`, `constraints` (ví dụ khoảng giá), `seed_product_id`; trường không xác định để `null`/rỗng, không tự bịa.
6. **Ảnh sản phẩm:** Dũng bổ sung `image_url` có thể rỗng cùng thông tin nguồn/ghi chú quyền sử dụng; Hiệu hiển thị ảnh dự phòng khi thiếu URL. Nội dung catalog như title, brand, category và tags giữ nguyên tiếng Anh.
7. **Danh mục mặc định là ưu tiên xếp hạng, không phải lọc cứng.** Nếu UI có chế độ “Chỉ trong danh mục”, phải là lựa chọn riêng và thể hiện rõ số kết quả sau lọc.

## Phân vai nhóm 6 thành viên

Nhóm nâng cấp demo theo các quyết định trên. Mỗi thành viên làm trên nhánh riêng, thống nhất schema/API trước khi tích hợp và gửi pull request; không sửa trực tiếp `main`.

| Thành viên | Phần việc | Đầu ra dự kiến | Phụ thuộc |
|---|---|---|---|
| **Hảo — trưởng nhóm** | Quản lý phạm vi/tiến độ; giữ tài liệu quyết định này làm hợp đồng chung; duyệt schema/API giữa UI–parser–agent, tiêu chí nghiệm thu và tích hợp PR. | Schema/API được cả nhóm dùng thống nhất, checklist nghiệm thu, bản tích hợp demo. | Điều phối liên tục; chốt thay đổi chung trước khi các nhánh phụ thuộc triển khai. |
| **Dũng — database & dữ liệu** | Tạo SQLite và script import lặp lại được cho `products`, `users`, `user_interactions`; giữ ID ẩn danh, liên kết khóa ngoại; bổ sung `image_url`/nguồn ảnh nếu có. | Schema/migration, database có thể tái tạo, kiểm tra dữ liệu và ghi chú nguồn. | Dùng quyết định tại mục trên; báo Hảo nếu schema nguồn buộc phải đổi. |
| **Hoàng — parser & truy vấn** | Xây parser nhận câu hỏi tiếng Anh và trả schema truy vấn đã thống nhất; ánh xạ ý định sang các trường trong catalog; báo trạng thái khi không hiểu. | Parser, bộ query mẫu tiếng Anh, xử lý trường thiếu/không chắc và kiểm thử. | Phối hợp Hảo về schema truy vấn, Cường về cách Coordinator tiêu thụ parser output. |
| **Cường — Coordinator & giải thích** | Nhận `user_id` + truy vấn cấu trúc; chỉ nạp interactions của user đó; tạo profile từ tín hiệu tích cực và fallback theo quyết định chung; chạy retrieval/ranking content-based và trả lý do dễ hiểu. | API Coordinator cập nhật, dùng lịch sử cá nhân đúng user, giải thích, kiểm thử không rò lịch sử chéo. | Phối hợp Dũng về truy vấn DB, Hoàng về parser output, Hảo về hợp đồng API. |
| **Hiệu — giao diện** | Làm toàn bộ giao diện bằng tiếng Anh theo kiểu sàn thương mại; thêm chọn hồ sơ demo, chat hỏi sản phẩm, ảnh/thẻ sản phẩm; không hiện danh sách lịch sử; gửi `user_id` và message theo API chung. | UI responsive với mọi nhãn/nút/thông báo bằng tiếng Anh, trạng thái tải/lỗi/không có ảnh/không có kết quả và kịch bản demo. | Có thể dựng bằng dữ liệu giả; nối parser/Coordinator sau khi hợp đồng được duyệt. |
| **Huy — QA & đánh giá** | Kiểm tra import/database, parser tiếng Anh, quyền tách lịch sử theo user, fallback khi chưa có rating tích cực, ranking và UI; báo cáo metric với giới hạn rõ. | Bộ test tích hợp, query tiếng Anh có kỳ vọng, báo cáo đánh giá tái lập và lỗi ưu tiên. | Nhận bản ghép lần lượt từ Dũng, Hoàng, Cường, Hiệu; báo lỗi cho chủ phần và Hảo. |

### Thứ tự làm tiếp theo

1. Cả nhóm đọc và dùng mục **Quyết định triển khai đã chốt** làm hợp đồng; Hảo quản lý thay đổi nếu phát sinh vướng mắc.
2. Dũng làm schema/import SQLite; Hoàng và Cường cùng khóa parser/API Coordinator; Hảo duyệt hợp đồng để tránh mỗi nhánh dùng một kiểu dữ liệu.
3. Hiệu dựng UI với dữ liệu giả theo hợp đồng, rồi kết nối database/parser/Coordinator.
4. Huy kiểm thử từng phần và luồng tích hợp, đặc biệt bảo đảm chỉ dùng lịch sử của user đang chọn.
5. Hảo tích hợp PR theo thứ tự Dũng → Hoàng/Cường → Hiệu; cả nhóm chạy kịch bản demo và chốt lỗi trước buổi trình bày.

## Mô hình hiện tại và phần cần cập nhật

Phần dưới đây ghi nhận **code/thí nghiệm hiện tại**, không thay thế quyết định triển khai mới ở trên. Chuẩn hóa tiếng Việt đã được bỏ khỏi luồng gợi ý (cấu hình, thí nghiệm và kết quả bên dưới đã chạy lại sau thay đổi). Các bảng này đo retrieval/ranking; không dùng chúng để khẳng định chất lượng cá nhân hóa theo lịch sử. Parser được đánh giá riêng bằng `python -m experiments.eval_parser` trên [experiments/parser_queries.json](experiments/parser_queries.json).

## Mô hình gợi ý: thí nghiệm và kết quả hiện tại (tham khảo)

Cấu hình mô hình hiện nằm ở [agents/model_config.py](agents/model_config.py) (`RecommenderConfig`): `BASELINE_CONFIG` là mô hình ban đầu, `DEFAULT_CONFIG` (`sublinear-tf+en-stopwords`, không chuẩn hóa tiếng Việt) là biến thể tốt nhất được chọn trên split `dev` của bộ Amazon `All_Beauty` và đang dùng trong code hiện tại.

Chạy lại thí nghiệm so sánh cấu hình (khoảng 1.5 phút) và đánh giá trên lịch sử mua thật:

```powershell
python -m experiments.run_experiments
python -m experiments.eval_interactions --k 10
python -m experiments.run_coordination_ablation
python -m experiments.eval_parser
```

Script `run_experiments` đánh giá mọi biến thể trên [data/catalog.csv](data/catalog.csv) (200 sản phẩm Amazon `All_Beauty`) và [experiments/queries.json](experiments/queries.json) (24 query: tự do tiếng Anh, theo sản phẩm seed và kết hợp; nhãn phân cấp 0/1/2). Trọng số trường chỉ được grid search trên split **dev** (12 query); split **test** (12 query) dùng để báo cáo. Kết quả đầy đủ: [experiments/results.md](experiments/results.md).

Kết quả trên split test (12 query, K = 5):

| Biến thể | P@5 | R@5 | NDCG@5 | MRR |
|---|---|---|---|---|
| V0 baseline (TF-IDF văn bản ghép) | 0.400 | 0.562 | 0.697 | 0.875 |
| V1 unigram | 0.417 | 0.583 | 0.713 | 0.892 |
| V2 sublinear TF | 0.433 | 0.604 | 0.719 | 0.896 |
| V3 English stop-words | 0.433 | 0.604 | 0.723 | 0.917 |
| **V4 sublinear TF + English stop-words** (mặc định) | **0.467** | **0.646** | **0.772** | **0.917** |
| V6 trọng số trường tối ưu trên dev | 0.367 | 0.514 | 0.639 | 0.833 |

Đánh giá bổ sung trên lịch sử tương tác thực tế [data/user_interactions.csv](data/user_interactions.csv) (42 người dùng có tương tác tích cực `rating >= 4.0`, dùng sản phẩm đầu làm seed, K = 10):

| Biến thể | HitRate@10 | Recall@10 | NDCG@10 | MRR |
|---|---|---|---|---|
| V0 baseline | 0.143 | 0.143 | 0.086 | 0.069 |
| `DEFAULT_CONFIG` (`sublinear-tf` + `en-stopwords`) | 0.071 | 0.071 | 0.071 | 0.071 |
| `fields-weighted` (`title=3, category=1, brand=0, description=2, tags=1`) | 0.190 | 0.163 | 0.093 | 0.076 |

Nhận xét:

- Trên catalog tiếng Anh dài/nhiều từ marketing của Amazon `All_Beauty`, kết hợp `sublinear_tf=True` (giảm độ lệch do lặp từ trong mô tả) và `stop_words="english"` giúp **V4** vượt trội trên cả tập `dev` (`NDCG@5 = 0.853`) lẫn `test` (`NDCG@5 = 0.772`, `MRR = 0.917`).
- Ngược lại, tách riêng TF-IDF theo từng trường lại làm giảm điểm khớp query ngữ nghĩa trên bộ `All_Beauty` (vì từ khóa có thể nằm ở `title` của sản phẩm này nhưng nằm ở `description` của sản phẩm khác), tuy nhiên lại tăng `HitRate@10` khi dự đoán các món khác loại cùng danh mục trong `user_interactions.csv`.
- Bỏ chuẩn hóa tiếng Việt không đổi kết quả: catalog và query đều tiếng Anh, nên V4 cho đúng số liệu như biến thể `vi-norm` cũ. `normalize_vietnamese` chỉ còn được `ExplanationAgent.explain()` (giải thích tiếng Việt cũ) và UI hiện tại dùng để so khớp từ khóa; không tham gia retrieval/ranking.

`tests/test_model.py` kiểm tra tokenizer tiếng Anh, cấu hình (không còn `normalize_vietnamese`), trọng số ranking, metric và hồi quy trên split test. `tests/test_query_parser.py` kiểm tra parser trên 30 câu hỏi mẫu, hợp đồng `StructuredQuery`, giá VND và các trạng thái `not_understood`.

## Dữ liệu và đánh giá

Dữ liệu hiện tại gồm **200 sản phẩm** ([data/catalog.csv](data/catalog.csv)), **52 hồ sơ người dùng ẩn danh** ([data/users.csv](data/users.csv)) và **117 lượt tương tác xác thực** ([data/user_interactions.csv](data/user_interactions.csv)), được trích xuất và làm sạch từ tập dữ liệu công khai **Amazon Reviews 2023 (`All_Beauty`)** qua [scripts/prepare_amazon_dataset.py](scripts/prepare_amazon_dataset.py) cho mục đích nghiên cứu học thuật; chi tiết nguồn gốc và schema xem [data/README.md](data/README.md). Mã nguồn phát hành theo MIT: [LICENSE](LICENSE).

Các metric hiển thị trên giao diện không thay thế đánh giá ranking offline:

- **Catalog coverage**: số sản phẩm được gợi ý / tổng số sản phẩm.
- **Intra-list diversity**: 1 - cosine similarity trung bình giữa các cặp sản phẩm được gợi ý.
- **Mean relevance**: cosine similarity trung bình giữa truy vấn người dùng và sản phẩm được xếp hạng.

Đánh giá Precision@K, Recall@K, NDCG@K và MRR được thực hiện offline thông qua `experiments/run_experiments.py` và `experiments/eval_interactions.py`.

## Kiểm tra

GitHub Actions chạy pytest trên Python 3.10 và 3.12 khi push/pull request. Bộ kiểm thử gồm 96 test case bao gồm điều phối (`CoordinatorAgent`), tải dữ liệu (`Catalog`, `Users`, `UserInteractions`), parser truy vấn tiếng Anh, mô hình/metric xếp hạng, giải thích, và kiểm thử luồng giao diện Streamlit (`AppTest`).

