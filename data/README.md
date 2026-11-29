# Dữ liệu Catalog Thực tế từ Wayfair WANDS (MIT License)

Bộ dữ liệu `catalog.csv` là tập con gồm **200 sản phẩm thương mại điện tử thực tế** được trích xuất và chuẩn hóa từ bộ dữ liệu chuẩn học thuật **WANDS (Wayfair Annotation Dataset)**.

## 1. Nguồn gốc & Giấy phép (Provenance & License)
- **Nguồn gốc chính thức:** [wayfair/WANDS (GitHub)](https://github.com/wayfair/WANDS) — bộ dữ liệu công khai do Wayfair phát hành phục vụ nghiên cứu hệ thống tìm kiếm và gợi ý sản phẩm (Search & Recommender Systems).
- **Giấy phép (License):** **MIT License** (xem bản sao giấy phép gốc tại [data/WANDS_LICENSE.txt](WANDS_LICENSE.txt)). Cho phép tự do sử dụng, sửa đổi, phân phối cho mục đích học thuật và thương mại khi giữ nguyên thông báo bản quyền.
- **Quyền riêng tư (Privacy):** Toàn bộ dữ liệu là metadata sản phẩm công khai; **hoàn toàn không chứa thông tin cá nhân khách hàng (PII)** hay dữ liệu giao dịch nhạy cảm.

## 2. Thống kê tập con (Catalog Summary)
- **Tổng số sản phẩm:** 200 sản phẩm (`P001` đến `P200`), lấy mẫu cân bằng từ 5 ngành hàng liên quan:
  - `Furniture` (40 sản phẩm)
  - `Lighting` (40 sản phẩm)
  - `Storage & Organization` (40 sản phẩm)
  - `Kitchen & Tabletop` (40 sản phẩm)
  - `Outdoor` (40 sản phẩm)
- **Lưu ý về giá (`price_vnd`) và thương hiệu (`brand`):** Bộ dữ liệu WANDS gốc không cung cấp trường giá bán và tên nhà sản xuất riêng lẻ, nên `price_vnd` được đặt bằng `0` (không bịa số liệu giá) và `brand` đặt là `Wayfair` để tương thích với schema hiện tại của ứng dụng.

## 3. Quy trình tiền xử lý dữ liệu (Data Pipeline)
Dữ liệu được tải trực tiếp từ kho WANDS chính thức, lọc các bản ghi đầy đủ thông tin, trích xuất đặc trưng từ `product_features` thành `tags` và xuất ra `data/catalog.csv` thông qua script:
```powershell
python scripts/prepare_wands_catalog.py
```

## 4. Từ điển dữ liệu (Data Dictionary)

| Cột (`Column`) | Kiểu dữ liệu | Bắt buộc | Mô tả | Ví dụ từ WANDS |
|---|---|---|---|---|
| `product_id` | `string` | Có | Mã định danh chuẩn hóa (`P001` – `P200`). | `P001` |
| `title` | `string` | Có | Tên sản phẩm từ `product_name`. | `Solid Wood Platform Bed` |
| `category` | `string` | Có | Danh mục cấp 1 từ `category hierarchy`. | `Furniture`, `Lighting` |
| `sub_category` | `string` | Không | Danh mục cấp 2 chi tiết. | `Bedroom Furniture` |
| `brand` | `string` | Có | Nguồn catalog (`Wayfair`). | `Wayfair` |
| `description` | `string` | Có | Mô tả chi tiết từ `product_description`. | `Good, deep sleep can be quite...` |
| `tags` | `string` | Có | Từ khóa thuộc tính trích xuất từ `product_class` và `product_features`, phân tách bằng `\|`. | `beds\|bedroom-furniture\|modern` |
| `price_vnd` | `integer` | Có | Giá bán (`0` vì WANDS không có trường giá). | `0` |
| `rating` | `float` | Không | Điểm đánh giá trung bình thực tế (`average_rating`, 1.0–5.0). | `4.5` |
| `review_count` | `integer` | Không | Số lượt đánh giá thực tế (`review_count`). | `15` |
