# E2E Flow — Interpreter Agent (`Agent = Model + Harness`)

> Tài liệu mô tả **luồng end-to-end đầy đủ** của `agents/interpreter` — **Interpreter Agent** trong hệ thống gợi ý đa tác tử (MAS-RS), viết đồng bộ theo cấu trúc của [`agents/item/docs/E2E_FLOW.md`](../../item/docs/E2E_FLOW.md).

---

## 1. Mở đầu — Interpreter Agent là gì trong demo này

**Interpreter Agent** là tác tử cửa vào (`User → Interpreter → Manager`) của hệ thống gợi ý đa tác tử. Nhiệm vụ duy nhất của nó là biến câu tin nhắn tự nhiên của người dùng (kèm ngữ cảnh phiên do tầng ứng dụng/LangGraph State cung cấp) thành một đối tượng **`InterpretedRequest`** có cấu trúc chặt chẽ để **Manager** điều phối các agent phía sau (`User Agent`, `Item Agent`, `Domain-Specific Agent`, `Searcher`, `Tools`, `Feedback Agent`, `Goal Planner`).

Agent **không** tự truy vấn catalog/database, **không** gọi Internet và **không** tự trả lời người dùng.

Agent được xây dựng theo mô hình **Agent = Model + Harness**:

- **Model:** Gemini (`gemini-3.5-flash-lite` mặc định) qua `agents/interpreter/model/client.py` (tự chọn `ChatGoogleGenerativeAI` khi có `langchain-google-genai`, hoặc `ChatOpenAI` OpenAI-compatible endpoint với `reasoning_effort="low"`).
- **Harness:** `agents/interpreter/harness/loop.py` cùng các package `config`, `schemas`, `prompts`, `guardrails`, `memory`, `context`, `termination`, `completion`, `finalizer`, `observability`, `node`.

**Điểm cốt lõi:** Harness chặn nhiễu bằng code trước khi gọi LLM, cung cấp ngữ cảnh đúng, điều phối vòng lặp kiểm chứng/sửa sai (reflection), chuẩn hóa output bằng rule xác định và ghi trace JSONL đầy đủ; LLM chỉ làm phần việc nó giỏi nhất là **hiểu ngôn ngữ tự nhiên**.

---

## 2. Phân vai: Harness — Guardrails — LLM — Verifier

| Thành phần | Vai trò | Không làm gì |
|---|---|---|
| **Harness** (`harness/loop.py`) | Điều phối toàn bộ run: tạo `run_id`/`Tracer`, gọi Pre-LLM Guardrails, dựng context, gọi Model, kiểm tra Termination (`max_steps=3`, `max_tokens=20_000`, `max_verify_failures=2`), chạy reflection repair, kích hoạt fallback và ghi `run_end` | Không tự hiểu ngữ nghĩa câu phức tạp thay LLM |
| **Guardrails** (`guardrails/policy.py`) | Chặn sớm bằng rule xác định `P1`–`P6` (rỗng, dấu câu, chỉ số sai, lặp ký tự, ký tự lẻ như `"c"`, câu chào/cảm ơn đơn thuần) và nhận diện lỗi tạm thời (`429`/`503`/timeout) | Không chặn câu có nhu cầu sản phẩm hợp lệ |
| **LLM** (Gemini) | Đọc system prompt + `<user_payload>`, phân loại 1 trong 7 `intent`, trích xuất `filters`, `search_query`, `rewritten_query`, `references`, `feedback_signal`, `routing_hints` | Không tự tìm sản phẩm, không bịa `item_id` ngoài `last_recommended_items` |
| **Verifier & Post-Rules** (`completion/checker.py`) | Kiểm tra khách quan ID tham chiếu (`verify_interpreted_request`); gửi `<completion_check passed="false">` để LLM sửa nếu có ID lạ; cuối cùng chạy `apply_post_llm_rules` (`G1`–`G8`) làm sạch dữ liệu | Không tin mù quáng mọi trường do LLM trả về |

```text
               ┌─────────────────────────── InterpreterHarness ───────────────────────────┐
User text      │  Pre-LLM Guardrails (P1-P6) ──[match]──► SHORT_CIRCUITED (0.00s)         │
+ Session  ───►│         │ [pass]                                                         │───► InterpretedRequest
  State        │  Memory + Context (<user_payload>) → Model (structured output)           │     (+ RunInfo trace)
               │         │                                                                │
               │         ▼                                                                │
               │  verify_interpreted_request() ──[fail]──► Reflection feedback (quay lại) │
               │         │ [pass / STUCK]                                                 │
               │         ▼                                                                │
               │  apply_post_llm_rules (G1-G8) → COMPLETED                                │
               └──────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Ví dụ xuyên suốt: phân tích câu hỏi tìm sản phẩm

Người dùng chạy CLI:

```powershell
python -m agents.interpreter.main "Tìm dầu gội cho tóc dầu dưới 250000 VND" --echo-trace
```

### Bước 1 — CLI nhận yêu cầu
`agents/interpreter/main.py`:
- Nhận tham số vị trí `query`, các cờ tùy chọn `--model`, `--echo-trace`, `--generic-domain`.
- Mặc định dùng `ALL_BEAUTY_DOMAIN` (đồng bộ với `data/items.csv`: 6 danh mục `Skin Care`, `Hair Care`, `Makeup`, `Fragrance`, `Personal Care`, `Nail Care`; `catalog_language="vi"`; `default_currency="VND"`).
- Gọi `InterpreterAgent.from_env(...)`. Thiếu API key → in thông báo lỗi, exit `2`.

### Bước 2 — Nạp `Config` và khởi tạo `InterpreterAgent`
- `config.py` nạp `.env` ở root repo rồi đến `agents/interpreter/.env` (nếu có), không ghi đè biến môi trường process.
- Tạo `Config` (frozen dataclass): `model` (`gemini-3.5-flash-lite`), `temperature=0.0`, `reasoning_effort="low"`, `timeout_s=15`, `max_retries=1`, `max_steps=3`, `max_verify_failures=2`, `history_window=6`.
- `model/client.py::build_model(cfg)` khởi tạo LLM client (`ChatGoogleGenerativeAI` hoặc `ChatOpenAI`).
- Khởi tạo `InterpreterHarness` với `Guardrails()` và `structured_method="json_schema"`.

### Bước 3 — Mở run, ghi `run_start` và chạy Pre-LLM Guardrails
`InterpreterHarness.run(inp)`:
1. Tạo `run_id = YYYYMMDD-HHMMSS-<6hex>` và `Tracer` ghi `agents/interpreter/.runs/<run_id>.jsonl`.
2. Emit event `run_start` (`model`, `domain`, `user_message`, `history_count`, `last_items_count`).
3. Gọi `self.guardrails.check(inp)` (`guardrails/policy.py::check_pre_llm_rules`):
   - **P1:** rỗng / chỉ khoảng trắng → `clarify`.
   - **P2:** chỉ dấu câu / ký tự đặc biệt / emoji → `clarify`.
   - **P3:** chỉ là số thứ tự (`1`, `2`, `#2`) không khớp `last_recommended_items` → `clarify`.
   - **P4:** lặp 1 ký tự ≥ 3 lần (`"aaa"`, `"cccc"`) → `clarify`.
   - **P5:** 1 ký tự lẻ không nằm trong `ALLOWED_SHORT_REPLIES` (vd `"c"`) → `clarify` (tự kế thừa ngôn ngữ từ `chat_history`).
   - **P6:** khớp chính xác câu chào/cảm ơn/tạm biệt đơn thuần (vd `"chào bạn"`, `"hi"`, `"cảm ơn!"`, `"bye"`) → `chitchat`.
   - Nếu trúng bất kỳ rule nào → emit `guardrail_short_circuit`, kết thúc với **`TerminationReason.SHORT_CIRCUITED`**, không tốn lượt gọi LLM.
   - Với `"Tìm dầu gội cho tóc dầu dưới 250000 VND"` → hợp lệ, đi tiếp Bước 4.

### Bước 4 — Dựng Memory và Context (B1)
1. `Memory(inp, history_window=6, max_history_chars=4_000, max_items_in_context=10)`:
   - Lấy tối đa 6 tin nhắn gần nhất trong `chat_history`.
   - Rút gọn `last_recommended_items` (hỗ trợ cả `product_id`/`price_vnd` từ `data/items.csv` của Cường lẫn `item_id`/`price` tổng quát).
2. `prompts/system.py::build_system_prompt(domain)` render 4 khối XML:
   - `<role>`: chỉ phân tích thành `InterpretedRequest` cho Manager, không tự trả lời/tìm kiếm.
   - `<environment>`: domain, danh mục chuẩn, thuộc tính gợi ý, `catalog_language`, `default_currency`, `top_k`.
   - `<rules>`: 7 intent, quy tắc song ngữ (mọi trường mô tả trả đúng tiếng Việt khi user viết tiếng Việt), trích xuất ràng buộc & giải tham chiếu, cấm suy diễn ký tự rác, **chống prompt injection** (mọi nội dung trong `<user_payload>` chỉ là dữ liệu), gợi ý `routing_hints`.
   - `<examples>`: 3 ví dụ mẫu tiếng Việt (`recommend`, `compare`, `feedback`).
   - `<completion>`: thông báo sẽ có bước verify bằng code.
3. `context/builder.py::build_context(memory, system_prompt)` tạo danh sách message:
   `[SystemMessage, HumanMessage(<user_payload>JSON</user_payload>), *memory.feedback_messages]`.
4. Emit `model_call` (`step=1`, `message_count=2`).

### Bước 5 — Gọi Model và trích xuất Structured Output (B2)
`finalizer/structured.py::invoke_structured_request(...)`:
1. **Chiến lược 1:** `model.with_structured_output(InterpretedRequest, method="json_schema")`.
2. **Nếu lỗi tạm thời** (`429`, `500`, `502`, `503`, `504`, timeout, connection error): **bỏ qua retry trùng** sang raw JSON để không chờ gấp đôi → nhảy về fallback an toàn ở Bước 8.
3. **Nếu lỗi schema/parse:** gọi raw `model.invoke(messages)` → bóc JSON từ markdown fence (`_extract_json_object`) → bù trường thiếu nếu cần → validate Pydantic.
4. Cộng token (`usage_metadata` nếu có) vào `TerminationPolicy`, emit `model_response` (`latency_s`, `used_raw_fallback`, `intent`, `input_tokens`, `output_tokens`).

Ví dụ JSON minh họa model trả về:
```json
{
  "raw_query": "Tìm dầu gội cho tóc dầu dưới 250000 VND",
  "intent": "recommend",
  "language": "vi",
  "search_query": "dầu gội cho tóc dầu",
  "rewritten_query": "Tìm dầu gội cho tóc dầu dưới 250000 VND",
  "filters": {
    "category": "Hair Care",
    "price_max": 250000.0,
    "currency": "VND",
    "include_features": ["dầu gội", "tóc dầu"],
    "top_k": 5
  },
  "references": { "is_followup": false },
  "routing_hints": ["user_agent", "item_agent"],
  "confidence": 0.95,
  "reasoning_summary": "Người dùng muốn tìm dầu gội cho tóc dầu dưới 250.000 VND."
}
```

### Bước 6 — Kiểm tra khách quan & Reflection repair (B5)
`completion/checker.py::verify_interpreted_request(candidate, inp)`:
- Nếu `last_recommended_items` có dữ liệu, kiểm tra mọi `resolved_item_ids` và `feedback_signal.target_item_ids` **phải nằm trong tập ID hợp lệ đã hiển thị**.
- Emit `completion_check` (`passed=true/false`, `detail`).
- **Nếu fail** (ví dụ model bịa `"P999"` khi danh sách trước chỉ có `["P001", "P003"]`):
  - `policy.record_verify_failure(detail)`.
  - Nếu chưa chạm `max_verify_failures=2`: thêm `HumanMessage(<completion_check passed="false">...)` vào `memory.feedback_messages` và quay lại Bước 4 để model tự sửa.
  - Nếu fail đủ `max_verify_failures`: dừng với `TerminationReason.STUCK` và chuyển sang Bước 7 (nơi rule `G7` vẫn cắt sạch ID lạ để bảo vệ Manager).

### Bước 7 — Hậu kiểm xác định (`apply_post_llm_rules`, `G1`–`G8`)
`completion/checker.py::apply_post_llm_rules(result, inp)`:
- **G1:** Giữ nguyên `raw_query`.
- **G2:** Đồng bộ `rewritten_query` & `search_query` (ép `search_query=""` cho `chitchat`, `out_of_scope`, `clarify`).
- **G3:** Kẹp `confidence` vào `[0.0, 1.0]` (cộng thêm `@field_validator` ngay trên schema).
- **G4:** Làm sạch `filters`: clamp `top_k` vào `[1, max_top_k]` (mặc định `default_top_k` cho `recommend`), clamp `min_rating` vào `[0, 5]`, xử lý giá âm, đảo nếu `price_min > price_max`, điền `currency` mặc định (`VND`), loại trùng feature.
- **G5:** Tự tạo `FeedbackSignal` mặc định nếu `intent == "feedback"` mà bị thiếu.
- **G6:** Loại trùng và giới hạn tối đa 3 `clarifying_questions`; ép `needs_clarification=True` nếu `intent == "clarify"`.
- **G7:** Loại trùng và **lọc bỏ mọi ID không thuộc `last_recommended_items`**.
- **G8:** Điền `routing_hints` mặc định theo `intent` nếu model bỏ trống.

### Bước 8 — Kết thúc run & ghi `run_end`
- Emit `run_end` (`reason`, `detail`, `steps`, `input_tokens`, `output_tokens`, `verify_failures`, `elapsed_s`, `intent`, `used_fallback`).
- Trả `InterpreterResult(run=RunInfo(...), request=InterpretedRequest(...))`.
- *(Nếu chạy qua `InterpreterAgent.run()` / `interpret()`, trả thẳng `InterpretedRequest` để gọn cho caller; nếu chạy qua `make_interpreter_node()`, ghi cả `state["interpreted_request"]` và `state["interpreter_run"]`.)*

---

## 4. Các prompt trong hệ thống

| File | Khi nào dùng | Nội dung chính |
|---|---|---|
| `agents/interpreter/prompts/system.py` | Mọi lượt có gọi LLM | 4 khối XML `<role>`, `<environment>`, `<rules>`, `<completion>` + `<examples>` |
| `agents/interpreter/context/builder.py` | Dựng `HumanMessage` từng bước | Đóng gói `user_message`, `recent_chat_history`, `last_recommended_items` trong thẻ `<user_payload>` |
| `agents/interpreter/completion/checker.py` | Khi verify fail (reflection) | Sinh `HumanMessage` chứa thẻ `<completion_check passed="false">` yêu cầu sửa |

---

## 5. Các luồng khác

### 5.1 Fast-path Zero-LLM (không khởi tạo model / không cần API key)
- Input `""`, `"..."`, `"aaaa"`, `"c"`, `"2"` (khi chưa có `last_recommended_items`), `"chào bạn"`, `"cảm ơn!"` → trả ngay `TerminationReason.SHORT_CIRCUITED` kèm trace JSONL.

### 5.2 Hội thoại nhiều lượt (giải tham chiếu)
- **Tầng Backend / LangGraph State** lưu `chat_history` và `last_recommended_items` từ lượt trước rồi bơm vào `InterpreterInput`.
- User chỉ gõ *"So sánh cái thứ nhất với cái thứ hai"* hoặc *"Cái thứ 2 mùi nồng quá"* → `Interpreter` map vị trí 1/2 sang đúng `product_id` (vd `P001`, `P003`) để `Manager` chuyển sang `Item Agent` / `Feedback Agent`.

### 5.3 Tích hợp LangGraph (`node.py`)
- `make_interpreter_node(agent)` hỗ trợ đọc từ `state["user_message"]` **hoặc** `state["messages"]` (chuẩn `MessagesState`), tự loại tin nhắn cuối bị trùng khỏi `chat_history`, và xuất:
  - `state["interpreted_request"]` (dict `InterpretedRequest`)
  - `state["interpreter_run"]` (dict `RunInfo`)

---

## 6. Các nhánh xử lý lỗi & reflection

| Tình huống | Hành vi |
|---|---|
| Input rỗng / dấu câu / lặp ký tự / ký tự lẻ `"c"` | Chặn ở `P1`–`P5`, `SHORT_CIRCUITED`, `intent="clarify"` |
| Câu chào/cảm ơn/tạm biệt đơn thuần | Chặn ở `P6`, `SHORT_CIRCUITED`, `intent="chitchat"` |
| Structured output lỗi schema/parse | Tự chuyển raw invoke + `_extract_json_object` + validate Pydantic |
| Lỗi `429`/`500`/`502`/`503`/`504`/timeout | Bỏ qua retry trùng → `FALLBACK` (`used_fallback=True`, `intent="recommend"`, `search_query=raw_query`) |
| LLM bịa `resolved_item_ids` / `target_item_ids` | `verify_interpreted_request` fail → reflection repair; quá `max_verify_failures` → `STUCK` và `G7` lọc bỏ ID lạ |
| Vượt `max_steps` hoặc `max_tokens` | Dừng `MAX_STEPS` / `BUDGET_EXHAUSTED`, dùng candidate gần nhất (đã sanitize) hoặc fallback |
| Extra field lạ trong input/output Pydantic | Chặn bằng `ConfigDict(extra="forbid")` |

---

## 7. Cấu trúc dữ liệu trao đổi

- **`InterpreterInput`**: `user_message`, `user_id`, `session_id`, `chat_history`, `last_recommended_items`, `domain_context`.
- **`InterpretedRequest`**: `raw_query`, `intent`, `language`, `search_query`, `rewritten_query`, `filters` (`QueryFilters`), `feedback_signal` (`FeedbackSignal | None`), `references` (`ReferenceResolution`), `needs_clarification`, `clarifying_questions`, `routing_hints`, `confidence`, `reasoning_summary`, `used_fallback`, `fallback_reason`.
- **`RunInfo`**: `reason` (`TerminationReason`), `detail`, `steps`, `input_tokens`, `output_tokens`, `verify_failures`, `elapsed_s`, `trace_path`, `run_id`.
- **`InterpreterResult`**: `run: RunInfo`, `request: InterpretedRequest`.

---

## 8. Vì sao thiết kế này tránh suy diễn sai & an toàn khi vận hành

- **Rào chắn trước LLM (`P1`–`P6`):** Ngăn LLM đoán bừa trên ký tự lẻ/nhiễu (từng gặp thực tế với input `"c"` khi có `chat_history`).
- **Tách dữ liệu khỏi chỉ dẫn:** System prompt 4 khối XML + `<user_payload>` giảm nguy cơ prompt injection.
- **Kiểm chứng khách quan bằng code:** Không cho phép `resolved_item_ids` bịa trôi xuống `Manager` / `Feedback Agent`.
- **Chịu lỗi có kiểm soát:** Không bao giờ làm sập pipeline khi API Gemini lỗi hoặc timeout; mọi lượt chạy đều để lại trace JSONL tại `agents/interpreter/.runs/`.

---

## 9. Phạm vi & hướng tích hợp với `ItemAgent` của Cường và `Manager`

- **Hiện tại:** `ALL_BEAUTY_DOMAIN` đã khớp sẵn 6 danh mục và đơn vị `VND` của `data/items.csv`. Đã kiểm chứng toàn bộ bằng **15 test** (`tests/test_interpreter.py`) + **5 test Harness** (`agents/interpreter/tests/test_interpreter_harness.py`) dùng model giả lập.
- **Khi ghép vào `Manager`:** `Manager` đọc `interpreted_request["search_query"]` + `filters` → gọi `ItemAgent.search_items(...)` / `find_similar_items(...)` / `vector_for(...)` của Cường → chuyển kết quả cho `ResponderAgent`.
- **Hạn chế hiện biết:** Chưa có memory compaction cho hội thoại rất dài (>24 lượt); chưa chạy đánh giá định lượng quy mô lớn (Intent Accuracy, Filter F1) trên tập câu hỏi gán nhãn thật.
