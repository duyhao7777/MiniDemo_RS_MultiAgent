# Parser truy vấn tiếng Anh (Hoàng)

> Nguồn thật: [agents/query_parser.py](../agents/query_parser.py). Schema đầu ra là
> `StructuredQuery` trong [agents/structured_query.py](../agents/structured_query.py)
> (giữ nguyên bản nháp của Cường để hai nhánh ghép không xung đột).

## 1. Cách dùng

```python
from agents import QueryParser, load_catalog

parser = QueryParser(load_catalog("data/catalog.csv"))   # tạo 1 lần, cache cùng Coordinator
result = parser.parse("moisturizing shampoo under $15", seed_product_id=None)

if not result.understood:          # status == "not_understood"
    ...                            # UI hỏi lại người dùng, KHÔNG gọi Coordinator
query = result.query               # StructuredQuery -> Coordinator
```

`result.to_dict()`:

```json
{
  "status": "ok",
  "reason": null,
  "warnings": [],
  "unknown_terms": [],
  "query": {
    "keywords": "moisturizing shampoo",
    "category": "Hair Care",
    "product_type": "shampoo",
    "constraints": {"min_price": null, "max_price": 375000},
    "seed_product_id": null
  }
}
```

## 2. Các trường của `StructuredQuery`

| Trường | Kiểu | Quy tắc |
|---|---|---|
| `keywords` | `str` | Câu hỏi đã tách token, bỏ stop-word tiếng Anh, từ đệm (`want`, `recommend`, `cheap`...), cụm giá và mã sản phẩm. Giữ từ loại/danh mục vì có ích cho TF-IDF. Giữ `free` để không mất nghĩa `sulfate free`. |
| `category` | `str \| None` | Luôn là **nhãn có trong catalog** (`Hair Care`, `Skin Care`, `Makeup`, `Nail Care`, `Fragrance`, `Personal Care`). Lấy từ từ đồng nghĩa (`perfume` → `Fragrance`) hoặc suy ra từ `product_type` theo dữ liệu catalog. Nhiều danh mục cùng lúc → `None` + cảnh báo. `fragrance-free` không bị hiểu là `Fragrance`. |
| `product_type` | `str \| None` | Một loại trong danh sách `PRODUCT_TYPES` (shampoo, nail polish, lipstick, ...). Chỉ trả về khi loại đó **có xuất hiện** trong `title/sub_category/tags` của catalog, đúng cách Coordinator lọc substring; nếu không có thì `None` + cảnh báo `product_type_not_in_catalog`. |
| `constraints.min_price` / `max_price` | `int \| None` (VND) | Cùng đơn vị với `Product.price_vnd`; USD quy đổi `× 25.000` như script import. |
| `seed_product_id` | `str \| None` | Sản phẩm UI đang mở (tham số `seed_product_id`) ưu tiên hơn mã gõ trong câu (`P012`). Mã không có trong catalog → `None` + cảnh báo. |

Category suy ra từ `product_type` được tính từ catalog: loại đó phải có ≥ 60% sản phẩm nằm trong cùng một danh mục (ví dụ `soap` trải trên nhiều danh mục nên không suy ra). Khi từ danh mục trong câu mâu thuẫn với loại (`foundation for sensitive skin`), parser chọn danh mục của loại vì cụ thể hơn và cảnh báo `category_conflicts_with_product_type`.

## 3. Giá

| Câu | Kết quả (VND) |
|---|---|
| `under $15`, `below 1,000,000 vnd`, `max 30 dollars`, `less than 300k` | `max_price` |
| `over $10`, `at least $5` | `min_price` |
| `between $5 and $20`, `$10-20`, `200k - 400k`, `from $40 to $10` | cả hai (tự đổi chỗ nếu ngược) |
| `around $40` | ±20%: 800.000–1.200.000 |
| `cheap`, `affordable` | không đặt giá, cảnh báo `vague_price_ignored` |

Số không có đơn vị: `< 1000` coi là USD (`assumed_currency_usd`), còn lại là VND (`assumed_currency_vnd`); `500k` không có đơn vị coi là VND. Hai số trần như `2 and 3` không bị hiểu là khoảng giá.

## 4. Trạng thái

| `status` | Khi nào | UI nên |
|---|---|---|
| `ok` | Hiểu được, không có gì phải giả định | Gọi Coordinator |
| `partial` | Có truy vấn dùng được nhưng `warnings` khác rỗng | Gọi Coordinator; có thể hiện ghi chú (ví dụ "Assumed prices in USD") |
| `not_understood` | Không có ý định sản phẩm nào | Không gọi Coordinator; hiện thông báo theo `reason` |

`reason` khi `not_understood`:

- `empty_message`: câu rỗng và không có seed.
- `unsupported_language`: có chữ tiếng Việt (ngoài phạm vi demo). Ký hiệu `đ`/`vnđ` đứng sau số vẫn được chấp nhận là đơn vị tiền.
- `no_product_terms`: không có seed, danh mục, loại sản phẩm, và không từ khóa nào có trong từ vựng catalog (ví dụ `asdf`, `hello, can you help me?`, `under $20`, `sunscreen SPF 50` vì catalog không có sunscreen).

`warnings` có thể gồm: `assumed_currency_usd`, `assumed_currency_vnd`, `swapped_price_bounds`, `conflicting_price_bounds`, `vague_price_ignored`, `multiple_categories`, `multiple_product_types`, `category_conflicts_with_product_type`, `product_type_not_in_catalog`, `unknown_terms` (danh sách ở `unknown_terms`), `unknown_seed_product_id`, `multiple_product_ids`, `ignored_product_id_in_message`.

## 5. Nối với Coordinator

- Nhánh Cường (`recommend_for_user(user_id, query, ...)`): truyền thẳng `result.query`.
- API hiện tại trên `main`:

  ```python
  coordinator.recommend(
      seed_product_id=query.seed_product_id,
      preferences=query.keywords,
      preferred_category=query.category,
  )
  ```

  (API này chưa lọc giá/`product_type`; bộ lọc đó nằm ở `_apply_constraints()` bên nhánh Cường.)

## 6. Kiểm thử và đánh giá

```bash
python -m pytest tests/test_query_parser.py
python -m experiments.eval_parser      # accuracy theo trường trên experiments/parser_queries.json
```

Bộ mẫu [experiments/parser_queries.json](../experiments/parser_queries.json) có 30 câu tiếng Anh (danh mục, loại, giá USD/VND, seed, câu mơ hồ, tiếng Việt, câu vô nghĩa); hiện đúng 100% trường được kiểm tra. Huy có thể thêm case vào file này; mỗi case chỉ chấm các trường ghi trong `expected`.

## 7. Giới hạn

- Rule-based: chỉ hiểu từ đồng nghĩa và loại sản phẩm có trong danh sách; không hiểu phủ định chung ("not for oily skin") ngoài cụm `fragrance-free`/`without fragrance`.
- `product_type` khớp substring (`comb` cũng khớp `combination`) để thống nhất với bộ lọc hiện tại của Coordinator; khi Dũng thêm cột `product_type` vào catalog thì đổi sang khớp chính xác.
- Tỷ giá 25.000 VND/USD cố định, giống lúc import dữ liệu.
