# Bộ quy tắc (Rules) của `Interpreter` Agent

Tài liệu này tổng hợp toàn bộ **quy tắc cứng (Hard Rules / Harness)** trong [rules.py](../agents/interpreter/rules.py) và **quy tắc mềm (Soft Rules / Prompt)** trong [prompts.py](../agents/interpreter/prompts.py) để dễ chỉnh sửa, kiểm thử và trình bày trong báo cáo đồ án.

---

## 1. Hard Rules trước khi gọi LLM (`check_pre_llm_rules`)

Chạy xác định bằng code Python **trước khi gọi Gemini API**: giúp phản hồi tức thì, không tốn token/latency và ngăn LLM "suy diễn quá tay" trên input nhiễu.

| Mã | Điều kiện | Hành động | Ví dụ |
|---|---|---|---|
| **P1** | Input rỗng hoặc chỉ khoảng trắng | Trả ngay `intent="clarify"`, `needs_clarification=True`, hỏi người dùng nhập nhu cầu | `""`, `"   "` |
| **P2** | Chỉ gồm dấu câu / ký tự đặc biệt / emoji (không có chữ hoặc số) | Trả ngay `intent="clarify"`, yêu cầu nhập rõ hơn | `"..."`, `"???"`, `"!!!"` |
| **P3** | Chỉ là số thứ tự (`1`, `2`, `#2`) | Nếu có `last_recommended_items` và số nằm trong phạm vi `[1, len(items)]` → **cho qua LLM** giải tham chiếu. Ngược lại → trả `intent="clarify"` | `"1"` khi chưa có sản phẩm nào |
| **P4** | Chuỗi lặp 1 ký tự từ 3 lần trở lên | Trả ngay `intent="clarify"` | `"aaa"`, `"cccc"`, `"zzzzz"` |
| **P5** | Chuỗi chỉ có 1 ký tự không nằm trong `ALLOWED_SHORT_REPLIES` | Trả ngay `intent="clarify"` (kể cả khi `chat_history` có câu trước!) | `"c"`, `"a"`, `"x"` |
| **P6** | Khớp chính xác câu chào / cảm ơn / tạm biệt đơn thuần (`EXACT_CHITCHAT_PHRASES`) | Trả ngay `intent="chitchat"`, `search_query=""` (0.00s, không gọi LLM) | `"chào bạn"`, `"hi"`, `"cảm ơn!"`, `"bye"` |

> **Các từ ngắn hợp lệ vẫn cho qua LLM (`ALLOWED_SHORT_REPLIES`):** `ok`, `oke`, `okay`, `có`, `co`, `không`, `khong`, `ko`, `k`, `ừ`, `u`, `vâng`, `dạ`, `yes`, `no`, `hi`, `hey`, `hello`, `alo`, `bye`, `thanks`, `thank`, `ty`, `thx`, `chào`.
>
> **Ngôn ngữ câu hỏi làm rõ:** Nếu input hiện tại không đủ dấu hiệu để nhận biết ngôn ngữ (như `"c"` hoặc `"..."`), hàm `_infer_clarify_language()` sẽ kế thừa ngôn ngữ từ tin nhắn user gần nhất trong `chat_history` (mặc định `"vi"`).

---

## 2. Soft Rules trong System Prompt (`prompts.py`)

Áp dụng khi câu hỏi đủ hợp lệ để gửi cho LLM:

1. **Đúng vai trò:** Chỉ phân tích thành JSON `InterpretedRequest` gửi `Manager`. Không tự trả lời user, không bịa sản phẩm, không tuyên bố đã tìm kiếm DB.
2. **Phân loại đúng 7 `intent`:** `recommend`, `compare`, `ask_detail`, `feedback`, `clarify`, `chitchat`, `out_of_scope`.
3. **Song ngữ Việt/Anh:**
   - Phát hiện `language` (`"vi"` hoặc `"en"`, kể cả tiếng Việt không dấu).
   - `rewritten_query` viết theo ngôn ngữ người dùng.
   - `search_query` viết theo `domain_context.catalog_language` (mặc định **`"vi"`** với `ALL_BEAUTY_DOMAIN` và `DomainContext`); để rỗng với `chitchat`, `out_of_scope`, `clarify`.
   - Các trường mô tả cho người đọc (`reasoning_summary`, `carried_constraints_summary`, `filters.category`, `include_features`, `exclude_features`, `liked_aspects`, `disliked_aspects`, `reason`) viết **đúng ngôn ngữ người dùng** (tiếng Việt khi user hỏi tiếng Việt).
4. **Trích xuất ràng buộc chính xác:** Chỉ trích xuất những gì người dùng nêu rõ hoặc kế thừa hợp lý từ lịch sử; tách `include_features` (ưu tiên) và `exclude_features` (loại trừ).
5. **Giải tham chiếu:** Dựa vào `last_recommended_items` khi user nói *"cái thứ 2"*, *"sản phẩm đầu tiên"*, *"nó"*.
6. **Chống suy diễn quá tay (Anti-Over-Interpretation):** Tuyệt đối không tự bịa ý nghĩa cho ký tự lẻ, lỗi gõ hay chuỗi vô nghĩa (vd `"c"`, `"asdf"`, `"abx"`, `"..."`) kể cả khi `recent_chat_history` có câu hỏi trước — bắt buộc phân loại `intent="clarify"`, `needs_clarification=true`, `search_query=""`.
7. **Gợi ý điều phối (`routing_hints`):** Chỉ mang tính gợi ý tham khảo cho `Manager` (`user_agent`, `item_agent`, `domain_agent`, `searcher`, `tools`, `feedback_agent`, `goal_planner`).

---

## 3. Hard Rules sau khi gọi LLM (`apply_post_llm_rules`)

Đảm bảo output trả về `Manager` luôn sạch, hợp lệ và nhất quán:

| Mã | Quy tắc |
|---|---|
| **G1** | Giữ nguyên `raw_query` đúng câu gốc người dùng (đã `.strip()`). |
| **G2** | Nếu `rewritten_query` rỗng thì gán bằng `raw_query`. Với `recommend` / `compare` / `ask_detail`, nếu `search_query` rỗng thì fallback về `raw_query`. Với `chitchat` / `out_of_scope` / `clarify`, ép `search_query = ""`. |
| **G3** | Clamp `confidence` về `[0.0, 1.0]` (có thêm `@field_validator` ngay trong `schemas.py`). |
| **G4** | Làm sạch `filters`: clamp `top_k` về `[1, max_top_k]` (mặc định `default_top_k` cho `recommend`), clamp `min_rating` về `[0.0, 5.0]`, xử lý giá âm, tự hoán đổi nếu `price_min > price_max`, điền `default_currency` nếu có giá mà thiếu đơn vị tiền, loại trùng `include_features` / `exclude_features`. |
| **G5** | Nếu `intent == "feedback"` mà LLM quên tạo `feedback_signal`, tự khởi tạo `FeedbackSignal` mặc định. |
| **G6** | Loại trùng và giới hạn tối đa 3 `clarifying_questions`; ép `needs_clarification=True` khi `intent == "clarify"` và điền câu hỏi mặc định nếu thiếu. |
| **G7** | Loại trùng `resolved_item_ids` và `resolved_item_names`. |
| **G8** | Nếu `routing_hints` rỗng thì điền mặc định theo `DEFAULT_ROUTING_BY_INTENT`; nếu có thì loại trùng giữ nguyên thứ tự. |

---

## 4. Fallback khi LLM gặp lỗi mạng / timeout / lỗi parse
1. **Chiến lược 1:** `with_structured_output(InterpretedRequest, method="json_schema")`.
2. **Chiến lược 2:** Gọi raw `llm.invoke(...)` → bóc JSON từ markdown fence (` ```json ... ``` `) → validate Pydantic.
3. **Hard fallback:** Trả `InterpretedRequest` an toàn (`intent="recommend"`, `search_query=raw_query`, `routing_hints=["user_agent", "item_agent"]`, `confidence=0.3`, `used_fallback=True`, `fallback_reason=...`).
