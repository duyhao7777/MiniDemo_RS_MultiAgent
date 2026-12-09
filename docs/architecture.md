# Kiến trúc và luồng dữ liệu

## Tech stack

- Python 3.10+ và Streamlit cho demo tương tác, dễ cài đặt và chạy trên máy cá nhân.
- scikit-learn `TfidfVectorizer` + cosine similarity cho gợi ý content-based. Catalog nhỏ nên không cần database, vector service, tài khoản API hay model từ xa.
- CSV làm nguồn catalog minh bạch, có schema đơn giản và dễ thay bằng dữ liệu khác.
- pytest và GitHub Actions kiểm thử logic trên Python 3.10/3.12.

## Thành phần/agent

| Agent | Nhiệm vụ | Đầu vào | Đầu ra |
|---|---|---|---|
| Coordinator | Kiểm tra request, điều phối pipeline và tổng hợp | ID seed, sở thích, danh mục, K | Recommendations + metrics |
| Profile | Ghép nội dung sản phẩm seed với từ khóa người dùng | Product seed / free text | UserProfile |
| Catalog | Chuẩn hóa tiếng Việt; TF-IDF riêng cho từng trường title/category/brand/description/tags, cosine similarity có trọng số (`RecommenderConfig`) | UserProfile | Candidate + similarity |
| Ranking | Điểm = similarity × 0.88, cộng 0.12 nếu khớp danh mục ưu tiên (cấu hình được) | Candidate | Điểm xếp hạng |
| Explanation | Tạo lý do dựa trên danh mục/tag chung, fallback cosine | Candidate + seed | Giải thích ngắn |
| Evaluation | Tính coverage, diversity nội tại, relevance trung bình | Danh sách xếp hạng + catalog | Ba metric mô tả |

Các agent chạy đồng bộ trong một ứng dụng Python. Coordinator gọi agent qua interface trực tiếp; không có message broker hay agent tự trị. Cách làm này giữ demo nhỏ, có thể lặp lại và dễ test. Giao diện chỉ hiển thị, không tự tính lại ranking.

## Luồng request

1. Streamlit đọc `data/catalog.csv` và khởi tạo catalog/vectorizer một lần.
2. Người dùng chọn sản phẩm seed hoặc nhập sở thích; có thể chọn danh mục ưu tiên và K.
3. Coordinator kiểm tra ID/limit; Profile tạo truy vấn.
4. Catalog vector hóa query, tính similarity với từng item và loại seed; Ranking áp dụng điểm cộng danh mục rồi sắp xếp.
5. Explanation tạo lý do cho từng item. Evaluation tính metric trên danh sách hiện tại.
6. Streamlit hiển thị card kết quả, giá, điểm và metric.

## Ranh giới và hạn chế

- Không có định danh người dùng, lịch sử click/mua, collaborative filtering, inventory, API hay thông tin cá nhân.
- Catalog là synthetic; kết quả minh họa logic và UX, không phải khuyến nghị mua hàng thực.
- Catalog và truy vấn được chuẩn hóa về tiếng Việt không dấu (kể cả `đ` → `d`), nên mất phân biệt giữa các từ chỉ khác dấu và chưa tách từ ghép. Dữ liệu thực cần đánh giá lại; xem `experiments/`.
- Catalog nhỏ nên vectorizer fit trong RAM. Catalog lớn cần indexing và benchmark riêng.
- Coverage ở đây là tỷ lệ item trong catalog được hiển thị trong một request; không phải coverage tổng hợp qua nhiều người dùng.
- Diversity và mean relevance là proxy metric; cần tập relevance labels để tính Precision@K/Recall@K/NDCG.

## Điều phối và trace (thành viên 4)

- `Coordinator.recommend()` giữ nguyên signature/ValueError cũ để tương thích `app.py` và test hiện có.
- `Coordinator.recommend_with_trace()` chạy cùng pipeline nhưng đo `profile/retrieval/ranking/explanation/evaluation (ms)` và trả `RecommendTrace(num_candidates, num_ranked, extra)`.
- `preferred_category` lạ không raise; ghi `extra["unknown_preferred_category"]`, bonus = 0. `candidates=[]` trả `([], zeros, extra={"empty_candidates": True})`.
- Hợp đồng chi tiết: `docs/agent_contracts.md`. Ablation pipeline vs monolith: `python -m experiments.run_coordination_ablation`.

