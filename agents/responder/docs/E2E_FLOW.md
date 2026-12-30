# E2E Flow — Responder Agent (`Agent = Model + Harness`)

> Tài liệu mô tả **luồng end-to-end đầy đủ** của `agents/responder` — **Responder Agent** trong hệ thống gợi ý đa tác tử (MAS-RS), viết đồng bộ theo cấu trúc của [`agents/item/docs/E2E_FLOW.md`](../../item/docs/E2E_FLOW.md).

---

## 1. Mở đầu — Responder Agent là gì trong demo này

**Responder Agent** là tác tử cửa ra (`Manager → Responder → User`) của hệ thống gợi ý đa tác tử. Nhiệm vụ của nó là chuyển dữ liệu có cấu trúc đã kiểm chứng từ **Manager** (danh sách sản phẩm từ `Item Agent`, lý do/điểm tương đồng, ghi chú từ `Domain-Specific Agent`, `Searcher`, `Tools`, `Reflector`, tóm tắt phản hồi từ `Feedback Agent`, hoặc thông báo lỗi) thành câu trả lời Markdown tự nhiên, dễ đọc và **trung thực tuyệt đối**.

Agent **không** tự tìm thêm sản phẩm, **không** tự xếp hạng lại và **không** được tự bịa giá, rating, thành phần hay mã sản phẩm ngoài dữ liệu được cung cấp.

Agent được xây dựng theo mô hình **Agent = Model + Harness**:

- **Model:** Gemini (`gemini-3.5-flash-lite` mặc định) qua `agents/responder/model/client.py` (tự chọn `ChatGoogleGenerativeAI` khi có `langchain-google-genai`, hoặc `ChatOpenAI` OpenAI-compatible endpoint với `temperature=0.4`, `reasoning_effort="low"`).
- **Harness:** `agents/responder/harness/loop.py` cùng các package `config`, `schemas`, `prompts`, `guardrails`, `memory`, `context`, `termination`, `completion`, `finalizer`, `observability`, `node`.

**Điểm cốt lõi:** Harness chọn chế độ trả lời xác định, chạy fast-path zero-LLM khi không cần suy luận, **kiểm chứng grounding bằng code sau mỗi lần LLM trả lời** (kèm vòng reflection tự sửa nếu LLM bịa `item_id`), đảm bảo fallback an toàn khi lỗi API và ghi trace JSONL đầy đủ.

---

## 2. Phân vai: Harness — Guardrails — LLM — Grounding Verifier

| Thành phần | Vai trò | Không làm gì |
|---|---|---|
| **Harness** (`harness/loop.py`) | Điều phối toàn bộ run: tạo `run_id`/`Tracer`, gọi mode guardrails, dựng context, gọi Model, kiểm tra Termination (`max_steps=3`, `max_tokens=25_000`, `max_verify_failures=2`), chạy vòng reflection sửa ID bịa, fallback Markdown và ghi `run_end` | Không tự diễn đạt câu văn mượt mà thay LLM ở các mode phức tạp |
| **Guardrails** (`guardrails/policy.py`) | Phân loại chế độ trả lời `R1`–`R9` (`determine_mode`); xử lý **Zero-LLM** cho `error`, `clarification`, `no_results`; dựng fallback Markdown xác định từ dữ liệu thật; nhận diện lỗi tạm thời (`429`/`503`/timeout) | Không bao giờ lộ stack trace hay tên lỗi kỹ thuật ra cho người dùng |
| **LLM** (Gemini) | Đọc `<verified_data>`, diễn đạt câu trả lời tự nhiên đúng ngôn ngữ (`vi`/`en`) và đúng format theo `mode`, trích `referenced_item_ids`, đề xuất 2–3 `suggested_followups` | Không tự bịa sản phẩm/giá/rating, không lộ tên agent nội bộ (`Manager`, `Reflector`...) |
| **Grounding Verifier** (`completion/checker.py`) | Đối chiếu `referenced_item_ids` với tập `item_id` thật từ `Manager` (`verify_grounding`), tách ID bịa vào `ungrounded_item_ids`, chỉ dựng `display_items` từ item hợp lệ; nếu fail thì gửi `<completion_check passed="false">` để LLM viết lại | Không chấp nhận câu trả lời rỗng hoặc nhắc đến ID giả |

```text
                ┌────────────────────────── ResponderHarness ───────────────────────────┐
Manager output  │  Guardrails: determine_mode (R1-R9)                                   │
(items, notes,  │    ├─ error / clarification / no_results ─► Zero-LLM (SHORT_CIRCUITED)│
 feedback, ...) │    └─ recommendation / comparison / detail / feedback / chitchat...   │───► ResponderOutput
       ────────►│         │                                                             │     (message,
                │  Memory + Context (<verified_data>) → Model (DraftedResponse)         │      display_items,
                │         │                                                             │      grounding_verified)
                │         ▼                                                             │     (+ RunInfo trace)
                │  verify_grounding() + check_response_completion()                     │
                │    ├─ fail (ID bịa / rỗng) ─► Reflection feedback (quay lại)          │
                │    └─ pass / STUCK / FALLBACK ─► Kết thúc & ghi JSONL trace           │
                └───────────────────────────────────────────────────────────────────────┘
```

---

## 3. Ví dụ xuyên suốt: tổng hợp gợi ý từ `data/items.csv`

Người dùng chạy CLI:

```powershell
python -m agents.responder.main "Gợi ý dầu gội cho tóc dầu dưới 250000 VND" --echo-trace
```

### Bước 1 — CLI nhận yêu cầu và dữ liệu mẫu từ catalog Cường
`agents/responder/main.py`:
- Nhận `query`, `--intent` (mặc định `"recommend"`), `--model`, `--echo-trace`.
- Tạo 2 item thật lấy từ `data/items.csv`: `P001` (*Dầu gội Bạch Mai Quả Bơ & Dừa – 650ml*, `195000 VND`, `4.7/5`) và `P003` (*Dầu gội Bạch Mai Oải Hương & Gỗ Thông – 650ml*, `220000 VND`, `4.9/5`).
- Gọi `ResponderAgent.from_env(...)` và `respond_with_trace(...)`.

### Bước 2 — Nạp `Config` và khởi tạo `ResponderHarness`
- `config.py` nạp `.env` root rồi đến `agents/responder/.env` (nếu có).
- `Config` mặc định: `model="gemini-3.5-flash-lite"`, `temperature=0.4`, `reasoning_effort="low"`, `timeout_s=20`, `max_retries=1`, `use_llm_for_simple_modes=False`, `max_steps=3`, `max_verify_failures=2`, `history_window=4`.
- `model/client.py::build_model(cfg)` khởi tạo LLM client (`ChatGoogleGenerativeAI` hoặc `ChatOpenAI`).

### Bước 3 — Guardrails chọn `mode` (`R1`–`R9`) và mở trace
`ResponderHarness.run(inp)`:
1. Tạo `run_id` và `Tracer` ghi `agents/responder/.runs/<run_id>.jsonl`.
2. Gọi `self.guardrails.check(inp)` → `determine_mode(inp)`:
   - **R1:** có `error_message` → `error` *(Zero-LLM)*.
   - **R2:** `intent=="clarify"` hoặc có `clarifying_questions` mà chưa có item → `clarification` *(Zero-LLM)*.
   - **R3:** `intent=="feedback"` → `feedback_ack`.
   - **R4:** `intent=="chitchat"` → `chitchat`.
   - **R5:** `intent=="out_of_scope"` → `out_of_scope`.
   - **R6:** intent tìm kiếm nhưng `recommended_items` rỗng (và không có `search_summary`/`domain_notes`/`tool_outputs`) → `no_results` *(Zero-LLM)*.
   - **R7:** `intent=="compare"` → `comparison`.
   - **R8:** `intent=="ask_detail"` → `detail`.
   - **R9:** mặc định → `recommendation`.
3. Emit `run_start` (`model`, `mode`, `language`, `items_count`).
4. Với ví dụ này: `mode="recommendation"` → đi tiếp Bước 4.

### Bước 4 — Dựng Memory và Context (B1)
1. `Memory(inp, history_window=4, max_history_chars=3_000)` lấy tối đa 4 lượt lịch sử gần nhất.
2. `prompts/system.py::build_system_prompt(domain_name, mode, language)` render 4 khối XML:
   - `<role>`: chuyển dữ liệu đã kiểm chứng thành câu trả lời tự nhiên, trung thực.
   - `<environment>`: `domain_name`, `mode`, ngôn ngữ bắt buộc (`tiếng Việt` / `English`).
   - `<rules>`: chống ảo giác (chỉ nêu fact có trong `<verified_data>`, thiếu thì nói rõ chưa có), không bịa `item_id`, không lộ tên agent nội bộ, chống prompt injection, format chi tiết cho từng `mode`, đề xuất 2–3 `suggested_followups`.
   - `<completion>`: thông báo sẽ có kiểm tra grounding bằng code.
3. `context/builder.py::build_context(memory, mode, system_prompt)`:
   - Gọi `item.to_prompt_dict()` để lược bỏ field nội bộ nặng (`image_url`, `metadata`, dict rỗng).
   - Bỏ các khóa rỗng khỏi payload.
   - Bọc payload trong `<verified_data>...</verified_data>` và gắn kèm `*memory.feedback_messages` (nếu đang ở vòng reflection).
4. Emit `model_call` (`step=1`, `mode="recommendation"`, `message_count=2`).

### Bước 5 — Gọi Model để sinh `DraftedResponse` (B2)
`finalizer/structured.py::invoke_drafted_response(...)`:
1. **Chiến lược 1:** `model.with_structured_output(DraftedResponse, method="json_schema")`.
2. **Nếu lỗi tạm thời** (`429`, `500`, `502`, `503`, `504`, timeout, connection error): **bỏ qua retry trùng** → nhảy về fallback Markdown xác định (Bước 7).
3. **Nếu lỗi schema/parse:** raw `model.invoke(messages)` → bóc JSON từ markdown fence → nếu vẫn là văn bản thuần thì gói thành `DraftedResponse` và tự quét `item_id` hợp lệ bằng `extract_mentioned_item_ids`.
4. Cộng token vào `TerminationPolicy`, emit `model_response` (`latency_s`, `used_raw_fallback`, `referenced_item_ids`, `input_tokens`, `output_tokens`).

Ví dụ `DraftedResponse` minh họa:
```json
{
  "message": "Dưới đây là 2 dầu gội phù hợp cho tóc dầu dưới 250.000 VND:\n\n1. **Dầu gội Bạch Mai Quả Bơ & Dừa – 650ml** — Bạch Mai, 195,000 VND, 4.7/5 (1175 đánh giá)\n   - Kiểm soát dầu thừa, giữ tóc bồng xốp lâu cho tóc dầu nhanh bết.\n2. **Dầu gội Bạch Mai Oải Hương & Gỗ Thông – 650ml** — Bạch Mai, 220,000 VND, 4.9/5 (199 đánh giá)\n   - Không paraben/silicone/dầu khoáng, phù hợp tóc dầu nhanh bết.",
  "referenced_item_ids": ["P001", "P003"],
  "suggested_followups": [
    "So sánh chi tiết P001 và P003 giúp mình",
    "Có loại nào rẻ hơn 180.000 VND không?"
  ]
}
```

### Bước 6 — Kiểm chứng Grounding & Reflection tự sửa (B5)
1. `completion/checker.py::verify_grounding(draft, inp, mode)`:
   - Tách `referenced_item_ids` thành ID hợp lệ và `ungrounded_item_ids` (ID lạ/bịa).
   - Dựng `display_items` (cho UI hiển thị thẻ sản phẩm) **chỉ** từ item hợp lệ theo đúng thứ tự; nếu model bỏ trống ID ở mode `recommendation`/`comparison`/`detail` thì bù bằng `inp.recommended_items`.
   - Giới hạn tối đa 3 `suggested_followups` (bù mặc định nếu rỗng).
   - Đặt `grounding_verified = (len(ungrounded_item_ids) == 0)`.
2. `check_response_completion(verified_output, inp)`:
   - Pass nếu `message` không rỗng **và** `grounding_verified == True`.
   - Emit `completion_check` (`passed`, `detail`).
3. **Nếu fail** (ví dụ model lỡ ghi `referenced_item_ids=["P001", "P999"]`):
   - `policy.record_verify_failure(detail)`.
   - Nếu chưa chạm `max_verify_failures=2`: thêm `HumanMessage(<completion_check passed="false">...)` liệt kê rõ ID bịa `['P999']` và tập ID hợp lệ `['P001', 'P003']` → quay lại Bước 4 để model tự viết lại.
   - Nếu fail đủ `max_verify_failures`: dừng với `TerminationReason.STUCK`, trả bản `verified_output` đã **lọc sạch `P999` khỏi `display_items` và `referenced_item_ids`**.

### Bước 7 — Fallback Markdown xác định khi API lỗi
Nếu LLM lỗi mạng/timeout/trả rỗng:
- `guardrails/policy.py::build_deterministic_output(inp, mode, used_fallback=True, fallback_reason=...)`.
- Tự dựng danh sách Markdown sạch từ dữ liệu thật của `recommended_items` (`title`, `brand`, `format_price` định dạng `195,000 VND`, `rating`, `review_count`, `reason`/`evidence`).
- Vẫn giữ **`grounding_verified=True`**, không mất dữ liệu sản phẩm và không crash.

### Bước 8 — Kết thúc run & ghi `run_end`
- Emit `run_end` (`reason`, `detail`, `mode`, `steps`, `input_tokens`, `output_tokens`, `verify_failures`, `elapsed_s`, `grounding_verified`, `ungrounded_item_ids`, `used_fallback`).
- Trả `ResponderResult(run=RunInfo(...), output=ResponderOutput(...))`.

---

## 4. Các prompt trong hệ thống

| File | Khi nào dùng | Nội dung chính |
|---|---|---|
| `agents/responder/prompts/system.py` | Mọi lượt có gọi LLM | 4 khối XML `<role>`, `<environment>`, `<rules>`, `<completion>` |
| `agents/responder/context/builder.py` | Dựng `HumanMessage` từng bước | Đóng gói dữ liệu đã kiểm chứng trong thẻ `<verified_data>` |
| `agents/responder/completion/checker.py` | Khi grounding check fail | Sinh `HumanMessage` chứa `<completion_check passed="false">` yêu cầu sửa |

---

## 5. Các luồng khác

### 5.1 Ba mode Zero-LLM (`SIMPLE_ZERO_LLM_MODES`)
- **`error`:** Xin lỗi nhẹ nhàng, không lộ `error_message` kỹ thuật.
- **`clarification`:** Trình bày gạch đầu dòng 1–3 câu hỏi từ `clarifying_questions`.
- **`no_results`:** Báo chưa tìm thấy sản phẩm khớp và gợi ý cách nới khoảng giá/bỏ bớt tiêu chí.
- Tất cả đều trả ngay `TerminationReason.SHORT_CIRCUITED` (0.00s, không gọi LLM).

### 5.2 Tích hợp LangGraph & tương thích thẳng với `ItemAgent` của Cường (`node.py`)
`make_responder_node(agent)` tự chuẩn hóa `recommended_items` khi nhận trực tiếp từ `ItemAgent.SimilarItem` hoặc `data/items.csv`:
- `product_id` → `item_id`
- `price_vnd` → `price` + mặc định `currency="VND"`
- `similarity` → `score`
- Các trường đặc thù khác (như `sub_category`) → tự chuyển vào `attributes` (giữ hợp lệ `extra="forbid"`).
- Đầu ra ghi vào state: `state["response"]`, `state["final_answer"]`, và `state["responder_run"]`.

---

## 6. Các nhánh xử lý lỗi & reflection

| Tình huống | Hành vi |
|---|---|
| `error_message` có giá trị | Mode `error`, `SHORT_CIRCUITED`, không lộ stack trace |
| `intent="clarify"` hoặc thiếu sản phẩm | Mode `clarification` / `no_results`, `SHORT_CIRCUITED` |
| LLM bịa `item_id` (vd `P999`) | `verify_grounding` tách vào `ungrounded_item_ids` → reflection yêu cầu sửa lại |
| Sửa quá `max_verify_failures` lần | Dừng `STUCK`, `grounding_verified=False`, `display_items` chỉ chứa item hợp lệ |
| Structured output lỗi schema/parse | Tự chuyển raw invoke → JSON fence → plain text (`extract_mentioned_item_ids`) |
| Lỗi `429`/`500`/`502`/`503`/`504`/timeout | Bỏ qua retry trùng → fallback Markdown (`used_fallback=True`, `grounding_verified=True`) |
| Extra field lạ trong input/output Pydantic | Chặn bằng `ConfigDict(extra="forbid")` |

---

## 7. Cấu trúc dữ liệu trao đổi

- **`RecommendedItem`**: `item_id`, `title`, `price`, `currency`, `category`, `brand`, `rating`, `review_count`, `score`, `reason`, `evidence`, `url`, `image_url`, `attributes`, `metadata`.
- **`ResponderInput`**: `user_query`, `intent`, `language`, `domain_name`, `interpreted_request`, `recommended_items`, `clarifying_questions`, `feedback_summary`, `reflection_notes`, `domain_notes`, `search_summary`, `tool_outputs`, `user_profile_summary`, `chat_history`, `error_message`.
- **`DraftedResponse`**: schema gọn cho LLM (`message`, `referenced_item_ids`, `suggested_followups`).
- **`ResponderOutput`**: `message`, `mode`, `language`, `referenced_item_ids`, `display_items`, `suggested_followups`, `grounding_verified`, `ungrounded_item_ids`, `used_fallback`, `fallback_reason`, `metadata`.
- **`RunInfo`**: `reason`, `detail`, `steps`, `input_tokens`, `output_tokens`, `verify_failures`, `elapsed_s`, `trace_path`, `run_id`.
- **`ResponderResult`**: `run: RunInfo`, `output: ResponderOutput`.

---

## 8. Vì sao thiết kế này chống ảo giác & giữ đúng dữ liệu từ RS

- **Không tự truy vấn / xếp hạng:** `Responder` chỉ nhận kết quả đã xác minh từ `Manager` / `Item Agent`.
- **Tách dữ liệu khỏi chỉ dẫn:** System prompt 4 khối XML + `<verified_data>` giảm prompt injection.
- **Kiểm chứng khách quan bằng code + Reflection:** Không tin mù quáng `referenced_item_ids` do LLM sinh ra; sai sẽ buộc sửa lại, hết lượt sẽ lọc bỏ ID giả khỏi `display_items`.
- **Graceful Fallback:** Kể cả khi LLM ngừng hoạt động, dữ liệu sản phẩm thật từ RS vẫn tới được tay người dùng một cách rõ ràng, đúng định dạng `VND`, không crash.

---

## 9. Phạm vi & hướng tích hợp với `Interpreter` và `ItemAgent` của Cường

- **Hiện tại:** Đã kiểm chứng toàn bộ bằng **10 test** (`tests/test_responder.py`) + **3 test Harness** (`agents/responder/tests/test_responder_harness.py`, bao gồm test reflection sửa `P999` → `["P001", "P003"]` và test map trực tiếp `SimilarItem` của Cường).
- **Luồng hoàn chỉnh khi ghép nhóm:**
  `User → InterpreterAgent → Manager → ItemAgent (search_items / find_similar_items / vector_for) → [Reflector] → ResponderAgent → User`.
- **Hạn chế hiện biết:** Kiểm chứng grounding hiện kiểm tra tự động ở mức `item_id` và cấu trúc (chưa có bộ kiểm tra từng con số giá/rating nằm bên trong câu chữ tự do của `message`); chưa bật streaming; chưa đánh giá quy mô lớn chất lượng diễn đạt trên bộ câu hỏi thật.
