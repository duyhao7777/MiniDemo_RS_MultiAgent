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
2. **Catalog Agent** chuẩn hóa tiếng Việt (bỏ dấu, kể cả `đ` → `d`), mã hóa từng trường title/category/brand/description/tags bằng TF-IDF (unigram + bigram) với trọng số riêng, tính cosine similarity có trọng số và tìm ứng viên.
3. **Ranking Agent** xếp hạng theo độ tương đồng; danh mục ưu tiên được cộng điểm nhẹ.
4. **Explanation Agent** tạo lý do từ danh mục/tag chung hoặc độ tương đồng.
5. **Evaluation Agent** tính coverage, độ đa dạng nội tại và độ liên quan trung bình của danh sách hiện tại.
6. **Coordinator Agent** điều phối các agent, loại sản phẩm nguồn và trả kết quả cho giao diện.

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

Cấu hình mô hình nằm ở [agents/model_config.py](agents/model_config.py) (`RecommenderConfig`): `BASELINE_CONFIG` là mô hình ban đầu, `DEFAULT_CONFIG` là biến thể được chọn và đang dùng trong ứng dụng. Chuẩn hóa tiếng Việt ở [agents/text_processing.py](agents/text_processing.py).

Chạy lại thí nghiệm (khoảng 15 giây):

```powershell
python -m experiments.run_experiments
```

Script đánh giá mọi biến thể trên cùng catalog và cùng tập query [experiments/queries.json](experiments/queries.json) (26 query: tự do có dấu/không dấu, theo sản phẩm seed và kết hợp; nhãn phân cấp 0/1/2). Trọng số trường chỉ được grid search trên split **dev**; split **test** dùng để báo cáo. Kết quả đầy đủ: [experiments/results.md](experiments/results.md).

Kết quả trên split test (13 query, K = 5):

| Biến thể | P@5 | R@5 | NDCG@5 | MRR |
|---|---|---|---|---|
| V0 baseline (TF-IDF văn bản ghép) | 0.477 | 0.882 | 0.867 | 0.910 |
| V1 + chuẩn hóa tiếng Việt | 0.477 | 0.888 | 0.919 | 0.962 |
| V3 + chuẩn hóa + sublinear TF | 0.477 | 0.888 | 0.928 | 0.962 |
| V4 + chuẩn hóa + TF-IDF theo trường (trọng số bằng nhau) | 0.462 | 0.867 | 0.870 | 0.865 |
| **V6 + chuẩn hóa + trọng số trường tối ưu trên dev** (mặc định) | 0.462 | 0.867 | **0.940** | **1.000** |

Nhận xét:

- Baseline dùng `strip_accents="unicode"` nhưng không đổi `đ` thành `d`, nên truy vấn có dấu như "điện thoại", "đi làm" không khớp catalog không dấu. Chuẩn hóa tiếng Việt là cải thiện lớn và rõ ràng nhất (NDCG@5 test 0.867 → 0.919).
- Tách trường với trọng số bằng nhau không giúp; cần chọn trọng số (title=1, category=1, brand=0.5, description=2, tags=2). V6 được chọn theo NDCG@5 trên dev (tiêu chí đặt trước), cho NDCG/MRR test cao nhất nhưng P@5/R@5 thấp hơn V1/V3 một chút.
- Tập query nhỏ (13 query mỗi split), nhãn do người phát triển mô hình tự gán nên có thể thiên lệch; chênh lệch vài phần trăm chỉ tương ứng với một hai query. Cần xác nhận lại trên tập đánh giá độc lập của thành viên 6 và dữ liệu của thành viên 2 trước khi chốt số liệu cho báo cáo.
- Hạn chế còn lại: chưa tách từ tiếng Việt, nên "làm" trong "đi làm" vẫn khớp "làm khô"/"làm đẹp"; chưa có từ đồng nghĩa ("smartphone" và "điện thoại").

`tests/test_model.py` kiểm tra chuẩn hóa, cấu hình, trọng số ranking, các metric và kiểm thử hồi quy: mô hình mặc định không được kém baseline trên split test.

## Dữ liệu và đánh giá

Catalog thương mại điện tử tổng hợp (sản phẩm, danh mục, thương hiệu, mô tả, tag) được viết riêng cho demo; không chứa dữ liệu khách hàng và không sao chép từ dataset bên ngoài. Dữ liệu phát hành theo **CC0 1.0**; xem [data/README.md](data/README.md). Mã nguồn phát hành theo MIT: [LICENSE](LICENSE).

Các metric mô tả dưới đây không thay thế đánh giá trên hành vi mua hàng thực:

- **Catalog coverage**: số sản phẩm được gợi ý / tổng số sản phẩm.
- **Intra-list diversity**: 1 - cosine similarity trung bình giữa các cặp sản phẩm được gợi ý.
- **Mean relevance**: cosine similarity trung bình giữa truy vấn người dùng và sản phẩm được xếp hạng.

Ứng dụng chưa có nhãn relevance hay lịch sử giao dịch, nên giao diện không hiện Precision@K, Recall@K hoặc NDCG; các metric này chỉ được tính offline trên tập query sơ bộ ở mục trên. Để đánh giá offline nghiêm túc, cần bổ sung tập kiểm thử có nhãn relevance và chia train/test theo thời gian.

## Kiểm tra

GitHub Actions chạy pytest trên Python 3.10 và 3.12 khi push/pull request. Unit test bao gồm loại trừ sản phẩm nguồn, thứ tự xếp hạng, truy vấn tự do, ưu tiên danh mục và metric cơ bản.

