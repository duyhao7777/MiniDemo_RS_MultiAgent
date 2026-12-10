# Dữ liệu Catalog & Người dùng Thực tế từ Amazon Reviews 2023

Bộ dữ liệu được trích xuất và làm sạch từ tập dữ liệu công khai **Amazon Reviews 2023** (ngành hàng `All_Beauty`) do nhóm nghiên cứu **McAuley Lab (UC San Diego)** công bố, bao gồm đầy đủ **dữ liệu sản phẩm**, **hồ sơ người dùng ẩn danh** và **lịch sử tương tác thực tế**.

## 1. Nguồn gốc & Quyền sử dụng (Provenance & Usage Terms)
- **Nguồn gốc chính thức:** [McAuley-Lab/Amazon-Reviews-2023 (Hugging Face)](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) — hai file gốc `meta_All_Beauty.jsonl` và `All_Beauty.jsonl`.
- **Phạm vi & Điều khoản sử dụng:** Tác giả không gắn giấy phép phần mềm chuẩn (như MIT/CC0) mà công bố công khai cho **mục đích nghiên cứu học thuật, đồ án tốt nghiệp và thử nghiệm hệ thống gợi ý (Academic / Research Use)**.
- **Quyền riêng tư (Privacy):** Chỉ giữ lại mã `user_id` ẩn danh do Amazon/McAuley Lab mã hóa sẵn (không chứa tên, email, địa chỉ hay bất kỳ thông tin định danh cá nhân PII nào).

## 2. Thống kê tập dữ liệu (Dataset Summary)
- **`data/catalog.csv` (200 sản phẩm, `P001` – `P200`):** Sản phẩm làm đẹp & chăm sóc cá nhân thực tế thuộc 6 danh mục: `Hair Care` (51), `Skin Care` (46), `Makeup` (31), `Personal Care` (30), `Nail Care` (25), `Fragrance` (17).
- **`data/users.csv` (52 người dùng, `U001` – `U052`):** Người dùng thực tế đã có tối thiểu 2 giao dịch xác thực (`verified_purchase=True`) trong tập 200 sản phẩm trên.
- **`data/user_interactions.csv` (117 lượt tương tác):** Lịch sử mua/đánh giá thực tế theo thời gian giữa `user_id` và `product_id`.

## 3. Quy trình tái tạo dữ liệu (Data Pipeline)
Dữ liệu được stream trực tiếp từ Hugging Face (không cần tải file gốc hàng trăm MB về máy) và xuất ra 3 file CSV chuẩn thông qua script:
```powershell
python scripts/prepare_amazon_dataset.py
```

## 4. Từ điển dữ liệu (Data Dictionary)

### `data/catalog.csv` (Danh mục sản phẩm)

| Cột (`Column`) | Kiểu dữ liệu | Bắt buộc | Mô tả | Ví dụ thực tế |
|---|---|---|---|---|
| `product_id` | `string` | Có | Mã định danh chuẩn hóa (`P001` – `P200`). | `P001` |
| `title` | `string` | Có | Tên sản phẩm trên Amazon. | `Howard LC0008 Leather Conditioner...` |
| `category` | `string` | Có | Ngành hàng phân loại cho Content-based & Ranking boost. | `Hair Care`, `Skin Care`, `Makeup` |
| `sub_category` | `string` | Không | Danh mục gốc từ Amazon (`main_category`). | `All Beauty` |
| `brand` | `string` | Có | Thương hiệu / cửa hàng (`store`). | `Howard Products` |
| `description` | `string` | Có | Mô tả chi tiết và tính năng sản phẩm. | `Clean and condition leather...` |
| `tags` | `string` | Có | Từ khóa thuộc tính phân tách bằng `\|`. | `skin-care\|organic\|moisturizing` |
| `price_vnd` | `integer` | Có | Giá bán quy đổi từ USD (`0` nếu sản phẩm không niêm yết giá). | `375000` hoặc `0` |
| `rating` | `float` | Không | Điểm đánh giá trung bình (`average_rating`, 1.0–5.0). | `4.8` |
| `review_count` | `integer` | Không | Tổng số lượt đánh giá (`rating_number`). | `10` |

### `data/users.csv` (Hồ sơ người dùng ẩn danh)

| Cột (`Column`) | Kiểu dữ liệu | Bắt buộc | Mô tả | Ví dụ |
|---|---|---|---|---|
| `user_id` | `string` | Có | Mã người dùng chuẩn hóa (`U001` – `U054`) dùng để chọn/đăng nhập trên demo. | `U001` |
| `source_user_id` | `string` | Có | Mã `user_id` ẩn danh gốc từ Amazon Reviews 2023. | `AFA26DYXVLJYTYZ3KET77GE27N2A` |
| `interaction_count` | `integer` | Có | Số sản phẩm người dùng đã mua/đánh giá trong catalog. | `2` |
| `avg_rating` | `float` | Có | Điểm đánh giá trung bình của người dùng. | `4.5` |
| `preferred_category` | `string` | Có | Danh mục người dùng tương tác nhiều nhất. | `Makeup` |

### `data/user_interactions.csv` (Lịch sử tương tác người dùng – sản phẩm)

| Cột (`Column`) | Kiểu dữ liệu | Bắt buộc | Mô tả | Ví dụ |
|---|---|---|---|---|
| `user_id` | `string` | Có | Mã người dùng tham chiếu tới `users.csv`. | `U001` |
| `product_id` | `string` | Có | Mã sản phẩm tham chiếu tới `catalog.csv`. | `P042` |
| `rating` | `float` | Có | Điểm người dùng đánh giá sản phẩm (1.0–5.0). | `4.0` |
| `verified_purchase` | `boolean` | Có | Xác nhận đã mua hàng thực tế trên Amazon. | `True` |
| `timestamp` | `date` | Có | Ngày tương tác (`YYYY-MM-DD`). | `2018-10-17` |
| `review_title` | `string` | Không | Tiêu đề nhận xét của người dùng. | `Not 100% sure how safe...` |
