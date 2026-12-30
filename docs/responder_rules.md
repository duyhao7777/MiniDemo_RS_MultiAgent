# Bộ quy tắc (Rules) của `Responder` Agent

Tài liệu này tổng hợp toàn bộ **quy tắc cứng (Hard Rules / Harness)** trong [rules.py](../agents/responder/rules.py) và **quy tắc mềm (Soft Rules / Prompt)** trong [prompts.py](../agents/responder/prompts.py) của `ResponderAgent`, giúp dễ chỉnh sửa, kiểm thử và trình bày trong báo cáo đồ án.

---

## 1. Hard Rules chọn chế độ trả lời (`determine_mode`)

Chạy xác định bằng code Python trước khi gọi LLM theo thứ tự ưu tiên từ trên xuống:

| Mã | Điều kiện | `mode` trả về | Gọi LLM? |
|---|---|---|---|
| **R1** | `error_message` có giá trị | `error` | **Không** (Zero-LLM, không lộ stack trace) |
| **R2** | `intent == "clarify"` hoặc có `clarifying_questions` mà chưa có item | `clarification` | **Không** (Zero-LLM) |
| **R3** | `intent == "feedback"` | `feedback_ack` | Có (fallback template nếu lỗi) |
| **R4** | `intent == "chitchat"` | `chitchat` | Có (fallback template nếu lỗi) |
| **R5** | `intent == "out_of_scope"` | `out_of_scope` | Có (fallback template nếu lỗi) |
| **R6** | `intent` thuộc `recommend`/`compare`/`ask_detail` nhưng `recommended_items` rỗng (và không có `search_summary`/`domain_notes`/`tool_outputs`) | `no_results` | **Không** (Zero-LLM) |
| **R7** | `intent == "compare"` | `comparison` | Có (fallback Markdown nếu lỗi) |
| **R8** | `intent == "ask_detail"` | `detail` | Có (fallback Markdown nếu lỗi) |
| **R9** | Mặc định | `recommendation` | Có (fallback Markdown nếu lỗi) |

*(Ba mode `error`, `clarification`, `no_results` nằm trong `SIMPLE_ZERO_LLM_MODES` để phản hồi tức thì và tránh hallucination. Có thể bật LLM cho các mode này bằng `use_llm_for_simple_modes=True`.)*

---

## 2. Soft Rules trong System Prompt (`prompts.py`)

1. **Chống ảo giác (Anti-Hallucination):** Chỉ nêu thông tin (tên, giá, đơn vị tiền, rating, thương hiệu, danh mục, thành phần, URL) có mặt trong dữ liệu JSON đã kiểm chứng từ `Manager`. Thiếu thông tin phải nói rõ chưa có dữ liệu, tuyệt đối không đoán.
2. **Không bịa sản phẩm:** `referenced_item_ids` chỉ được chứa `item_id` có trong `recommended_items`.
3. **Không lộ kiến trúc nội bộ:** Không nhắc tên các agent hệ thống (`Manager`, `Reflector`, `Item Agent`, `User Agent`, `Feedback Agent`...).
4. **Đúng ngôn ngữ & định dạng theo `mode`:** Trả đúng `language` (`vi`/`en`), ngắn gọn, dùng bullet/bảng Markdown khi cần (ví dụ bảng so sánh ở `comparison`).
5. **Gợi ý bước tiếp theo:** Đề xuất 2–3 câu `suggested_followups` tự nhiên theo ngôn ngữ người dùng.

---

## 3. Hard Rules kiểm chứng hậu kỳ (`verify_grounding`)

Chạy xác định ngay sau khi LLM trả `DraftedResponse`:

| Mã | Quy tắc |
|---|---|
| **G1** | Loại trùng `referenced_item_ids` và tách thành 2 tập: ID hợp lệ (`item_id` có trong `recommended_items`) và ID lạ/bịa (`ungrounded_item_ids`). Nếu có ID lạ sẽ ghi cảnh báo vào log. |
| **G2** | Dựng `display_items` (cho UI hiển thị thẻ sản phẩm) **chỉ** từ các item hợp lệ theo đúng thứ tự. Nếu LLM bỏ trống `referenced_item_ids` ở các mode `recommendation`/`comparison`/`detail`, fallback về `recommended_items` từ `Manager`. |
| **G3** | Loại trùng và giới hạn tối đa 3 `suggested_followups`; nếu LLM bỏ trống thì điền gợi ý mặc định từ `default_followups(mode, language)`. |
| **G4** | Gắn cờ `grounding_verified = (len(ungrounded_item_ids) == 0)`. |

---

## 4. Xử lý lỗi & Fallback (`is_transient_error` + `build_deterministic_output`)

1. **Chiến lược 1:** `with_structured_output(DraftedResponse, method="json_schema")`.
2. **Nếu lỗi tạm thời** (`429`, `500`, `502`, `503`, `504`, timeout, connection error): **bỏ qua retry trùng** sang raw invoke để tránh chờ gấp đôi → nhảy thẳng về `build_deterministic_output(..., used_fallback=True)`.
3. **Nếu lỗi schema/parse:** Gọi raw `llm.invoke(...)` → bóc JSON từ markdown fence → nếu vẫn là văn bản thuần thì gói vào `DraftedResponse` và quét ID hợp lệ bằng `extract_mentioned_item_ids`.
4. **Hard fallback:** Dựng câu trả lời Markdown sạch trực tiếp từ dữ liệu thật của `recommended_items` (`title`, `brand`, `format_price`, `rating`, `reason`/`evidence`), luôn giữ `grounding_verified=True`.
