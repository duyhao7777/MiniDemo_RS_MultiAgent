# Integration Contract — Domain-Specific Agent (Tích hợp Tương lai)

> **Lưu ý phạm vi:** Tài liệu này chỉ mô tả **public API và hợp đồng tích hợp** giữa `Manager / CoordinatorAgent` với `Domain-Specific Agent` cho giai đoạn sau. **Hiện tại module hoạt động hoàn toàn độc lập, chưa tích hợp vào Multi-Agent System của nhóm.**

---

## 1. Ranh giới trách nhiệm theo bài báo (IEEE Big Data 2024)
* **Table II (tr. 5378):** *Domain-Specific Agent* là tác nhân tinh chỉnh gợi ý (*recommendation refiner*) và biến đổi danh sách ứng viên sang định dạng đặc thù của lĩnh vực.
* **Figure 1 (tr. 5379):** Chỉ trao đổi prompt/response 2 chiều với **Manager**; không giao tiếp trực tiếp với User, không truy cập cơ sở dữ liệu hay lịch sử user, không thay thế *Item Agent*, *User Agent*, *Reflector* hay *Responder*.
* Kiến trúc **Generic Core + Strategy Pattern + Bounded 2-Call Gemini Workflow** là thiết kế kỹ thuật của nhóm nhằm dễ thay đổi domain khi nhóm chốt domain chính.

---

## 2. Cách đưa package vào repo nhóm (khi được duyệt)
1. Copy nguyên thư mục `domain_specific_agent/` (package không dấu cách) vào thư mục gốc repo hoặc cài dưới dạng package nội bộ.
2. **Không** copy file PDF bài báo, file `.env` cá nhân, hay các script demo/benchmark độc lập vào thư mục của thành viên khác.
3. Đảm bảo `.gitignore` của repo gốc chặn `.env` để không bao giờ commit API key.

---

## 3. Public API & Input Contract

### Khởi tạo một lần khi bật tính năng
```python
from domain_specific_agent import (
    DomainSpecificAgent,
    GeminiClient,
    GeminiDomainAgent,
)

# Khởi tạo qua Config (Model + Harness)
from domain_specific_agent import Config, GeminiDomainAgent, build_model

cfg = Config(domain="all_beauty", fallback_policy="strict")
domain_agent = GeminiDomainAgent(llm=build_model(cfg, mock=False), config=cfg)

# Chạy trực tiếp (nhẹ, trả DomainResult)
result = domain_agent.refine(ranked=ranked_all, query=structured_query, top_k=limit, raw_query=user_message)

# Hoặc chạy qua Harness (có Guardrails, Trace JSONL, Sandbox artifact & Code Verifier)
run_result = domain_agent.run_with_harness(ranked=ranked_all, query=structured_query, top_k=limit, raw_query=user_message)
```

### Vị trí gọi trong pipeline của Manager
`Catalog/Retrieval` $\rightarrow$ `Hard Filters chung` $\rightarrow$ `Ranking` $\rightarrow$ **`Domain-Specific Agent`** $\rightarrow$ `Reflector / Explanation / Responder / UI`

Truyền `ranked_all` (chưa cắt `top_k`) cùng `StructuredQuery` (hoặc `str`) và `raw_query` (câu hỏi gốc để không mất ý định gom nhóm/so sánh/phủ định):

```python
from domain_specific_agent import ContractError, GeminiError

try:
    result = domain_agent.refine(
        ranked=ranked_all,
        query=structured_query,
        top_k=limit,
        raw_query=user_message,
    )
    ranked = result.ranked_products()       # giữ nguyên kiểu RankedProduct gốc
    extra["domain_agent"] = result.to_dict()
except (GeminiError, ContractError) as exc:
    # Nếu dùng fallback_policy="strict", Manager tự quyết định fallback và ghi log
    ranked = ranked_all[:limit]
    extra["domain_agent_status"] = "baseline_fallback"
```

* **Tương thích đầu vào:** Chấp nhận `list[RankedProduct]` (duck typing), `list[CandidateItem]`, hoặc `list[dict]` (`item_id`/`product_id`, `title`, `description`, `category`, `product_type`, `attributes`, `metadata`, `score`).
* **Quyền riêng tư:** Không truyền `user_id`, lịch sử tương tác hay toàn bộ database vào agent. Tối đa `candidate_limit` (mặc định `20`) ứng viên hợp lệ mới được gửi sang Gemini ở bước Synthesis.

---

## 4. Output Contract (`DomainResult`)

`result.to_dict()` trả về JSON có cấu trúc nhất quán cho mọi domain:

| Trường | Mô tả |
|---|---|
| `domain`, `domain_version` | Tên và phiên bản domain đang chạy (vd: `all_beauty`, `2.0`). |
| `status` | `success` \| `insufficient_matches` \| `no_match` \| `unsupported_criteria` \| `ambiguous_request`. |
| `mode` | Mode đã thực thi (theo `supported_modes` trong `domain.json`: `shortlist`, `category_groups`, `product_comparison`, hoặc mode mở rộng qua Strategy). |
| `active_rules`, `requested_product_types` | Các luật domain và loại sản phẩm được kích hoạt. |
| `constraints` | Gồm `hard_constraints`, `soft_preferences`, `exclusions`. |
| `candidate_count`, `eligible_count`, `selected_count` | Tổng ứng viên vào, số ứng viên qua lọc cứng, số ứng viên được chọn ($\le \text{top\_k}$, có thể rỗng). |
| `items` | Danh sách item được chọn kèm `base_score` (không bị thay đổi), `domain_score`/`final_score`, `evidence` (`rule_id`, `status`, `source_field`, `matched_phrase`, `source_snippet`), `score_breakdown`, `selection_reason`. |
| `groups`, `comparison`, `transformation` | Payload biến đổi đặc thù theo `mode` (`transformation` linh hoạt cho mọi domain mới). |
| `rejection_summary` | Danh sách item bị loại bởi hard constraint / exclusion / sai `product_type` kèm lý do rõ ràng. |
| `llm_calls`, `execution_mode`, `fallback_used`, `warnings` | Siêu dữ liệu truy vết: `0` call khi rỗng, tối đa `2` call; nếu dùng `rule_based_fallback` sẽ ghi rõ `fallback_used=True` và lý do trong `warnings`. |

* **Trạng thái Evidence:** `catalog_claim`, `conflicting_claim`, `unknown`, `not_applicable`. Các cụm từ chỉ là thông tin catalog công bố, không phải chứng nhận độc lập hay y khoa.

---

## 5. Đổi Domain khi tích hợp
Xem hướng dẫn 10 bước tại [DOMAIN_GUIDE.md](DOMAIN_GUIDE.md):
* **Cùng kiểu nghiệp vụ:** Tạo thư mục `domains/<new_domain>/{domain,taxonomy,rules,scoring}.json` với `"strategy": "default"` rồi khởi tạo `GeminiDomainAgent(llm, domain="<new_domain>")` — không cần sửa core hay Manager.
* **Nghiệp vụ biến đổi mới** (vd: lịch trình du lịch, lộ trình học tập): Viết thêm class kế thừa `DefaultDomainStrategy` trong `strategies/` và đăng ký qua `register_strategy(...)`; payload mới được trả trong trường `transformation`.
