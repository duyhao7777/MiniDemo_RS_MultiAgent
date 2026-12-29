# Hướng dẫn Đổi sang Domain Mới (`DOMAIN_GUIDE.md`)

> Tài liệu này hướng dẫn chi tiết cách thay domain minh họa `all_beauty` bằng **domain chính của nhóm** (ví dụ: Du lịch, Giáo dục, Ẩm thực, Điện tử, Sách...) mà **không cần sửa Generic Core hay Model + Harness**.

---

## 1. Khi nào chỉ cần tạo file JSON? Khi nào cần viết thêm Python?

| Tình huống | Cần làm gì? | Có sửa Core / Harness không? |
|---|---|---|
| **Trường hợp 1:** Domain mới dùng các mode có sẵn (`shortlist`, `category_groups`, `product_comparison`) và luật dạng từ khóa / thuộc tính có cấu trúc | Chỉ tạo thư mục `domain_specific_agent/domains/<new_domain>/` gồm 4 file JSON và đặt `"strategy": "default"` | **Không** |
| **Trường hợp 2:** Domain mới cần phép biến đổi đặc thù (vd: *Travel Itinerary*, *Learning Pathway*, *Meal Plan*) hoặc luật chấm điểm/kiểm tra riêng | Tạo 4 file JSON **+** viết 1 file strategy mới trong `strategies/` kế thừa `DefaultDomainStrategy` và đăng ký vào `STRATEGY_REGISTRY` | **Không** |

---

## 2. Quy trình 10 bước thêm Domain mới

### Bước 1: Tạo thư mục cấu hình domain
```text
domain_specific_agent/domains/<new_domain>/
├── domain.json
├── taxonomy.json
├── rules.json
└── scoring.json
```

### Bước 2: Khai báo `domain.json`
```json
{
  "domain_id": "electronics",
  "display_name": "Consumer Electronics",
  "version": "1.0",
  "strategy": "default",
  "supported_modes": ["shortlist", "category_groups", "product_comparison"],
  "default_comparison_attributes": ["wireless", "water_resistant"],
  "safety_policy": "Do not invent hardware certifications or IP ratings not stated in catalog."
}
```

### Bước 3: Định nghĩa `taxonomy.json`
Khai báo `categories` (cùng alias chuẩn hóa) và `product_types` (id, category, aliases).

### Bước 4: Định nghĩa `rules.json`
Mỗi rule gồm: `id`, `label`, `query` (aliases câu hỏi), `evidence` (từ khóa khẳng định), `conflict` (từ khóa phủ định/mâu thuẫn), `categories`, `applicable_product_types`, `false_positive_patterns`, `default_weight`, `is_absence_rule`.

### Bước 5: Cấu hình `scoring.json`
Đặt `max_adjustment` và các trọng số `weights` (`attribute_match`, `preference_bonus`, `product_type_relevance`, `conflict_penalty`).

### Bước 6: Dùng `DefaultDomainStrategy` (mặc định)
Nếu `"strategy": "default"`, agent tự động dùng `DefaultDomainStrategy` cho toàn bộ pipeline.

### Bước 7: (Tùy chọn) Tạo Custom Strategy
Tạo `domain_specific_agent/strategies/<new_domain>.py` kế thừa `DefaultDomainStrategy`, chỉ override phương thức cần mở rộng (vd: `transform()` hoặc `validate_result()`) và đăng ký bằng `register_strategy("<name>", MyStrategy)` trong `strategies/__init__.py`.

### Bước 8: Chạy thử bằng CLI `main.py`
```powershell
cd "d:\MiniDemo_RS_MultiAgent\agents\Domain-Specific Agent"
..\..\.venv\Scripts\python.exe main.py --domain electronics --query "wireless headphones" --top-k 3 --echo-trace
```

### Bước 9: Viết test kiểm chứng
Tham khảo mẫu trong [tests/test_domain_independence.py](../tests/test_domain_independence.py) để kiểm tra nạp config, lọc ràng buộc, scoring và prompt sinh động cho domain mới.

### Bước 10: Khởi tạo trong code Python
```python
from domain_specific_agent import Config, GeminiDomainAgent, build_model

cfg = Config(domain="electronics")
agent = GeminiDomainAgent(llm=build_model(cfg, mock=False), config=cfg)
run_result = agent.run_with_harness(candidates, query="wireless headphones", top_k=3)
```

---

## 3. Tóm tắt file giữ nguyên vs file cần thêm

* **Giữ nguyên 100%:** Toàn bộ `harness/`, `guardrails/`, `termination/`, `memory/`, `context/`, `completion/`, `finalizer/`, `observability/`, `tools/`, `tasks/`, `model/`, `prompts/`, `knowledge.py`, `evidence.py`, `constraints.py`, `scoring.py`, `validation.py`, `agent.py`, `llm_agent.py`, `main.py`.
* **Tạo mới:** `domains/<new_domain>/*.json` (và tùy chọn `strategies/<new_domain>.py`).
