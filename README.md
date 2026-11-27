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
2. **Catalog Agent** mã hóa mô tả bằng TF-IDF (unigram + bigram), tính cosine similarity và tìm ứng viên.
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

| Thành viên | Trách nhiệm | Đầu ra | Phụ thuộc |
|---|---|---|---|
| 1. Điều phối & kiến trúc | Chốt phạm vi, hợp đồng dữ liệu/agent, tích hợp luồng gợi ý | `agents/coordinator.py`, sơ đồ kiến trúc | Không |
| 2. Dữ liệu & danh mục | Tạo catalog mẫu, kiểm tra schema và nguồn/license | `data/catalog.csv`, `data/README.md` | 1 |
| 3. Profile & truy hồi | Chuyển lựa chọn thành truy vấn, vector hóa và tìm ứng viên | `agents/profile_agent.py`, `agents/catalog_agent.py` | 1, 2 |
| 4. Xếp hạng & giải thích | Xếp thứ tự, tạo lý do gắn với sản phẩm | `agents/ranking_agent.py`, `agents/explanation_agent.py` | 2, 3 |
| 5. Giao diện & tích hợp | Xây dựng demo Streamlit, trình bày kết quả và metric | `app.py` | 1, 3, 4 |
| 6. QA, đánh giá & phát hành | Viết unit test, metric cơ bản, CI và hướng dẫn chạy | `tests/`, `.github/workflows/tests.yml`, README | 1-5 |

Thứ tự tích hợp: hợp đồng/schema (1) -> catalog (2) -> profile/truy hồi (3) -> xếp hạng/giải thích (4) -> giao diện (5) -> kiểm thử và phát hành (6). Các hạng mục độc lập trong từng vai trò có thể làm song song sau khi thống nhất schema.

## Dữ liệu và đánh giá

Catalog thương mại điện tử tổng hợp (sản phẩm, danh mục, thương hiệu, mô tả, tag) được viết riêng cho demo; không chứa dữ liệu khách hàng và không sao chép từ dataset bên ngoài. Dữ liệu phát hành theo **CC0 1.0**; xem [data/README.md](data/README.md). Mã nguồn phát hành theo MIT: [LICENSE](LICENSE).

Các metric mô tả dưới đây không thay thế đánh giá trên hành vi mua hàng thực:

- **Catalog coverage**: số sản phẩm được gợi ý / tổng số sản phẩm.
- **Intra-list diversity**: 1 - cosine similarity trung bình giữa các cặp sản phẩm được gợi ý.
- **Mean relevance**: cosine similarity trung bình giữa truy vấn người dùng và sản phẩm được xếp hạng.

Không có nhãn relevance hay lịch sử giao dịch, nên chưa tính Precision@K, Recall@K hoặc NDCG. Để đánh giá offline nghiêm túc, cần bổ sung tập kiểm thử có nhãn relevance và chia train/test theo thời gian.

## Kiểm tra

GitHub Actions chạy pytest trên Python 3.10 và 3.12 khi push/pull request. Unit test bao gồm loại trừ sản phẩm nguồn, thứ tự xếp hạng, truy vấn tự do, ưu tiên danh mục và metric cơ bản.

