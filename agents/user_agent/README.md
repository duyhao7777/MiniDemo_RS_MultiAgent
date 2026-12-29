# Module User Agent (`agents/user_agent`)

Module **Hybrid User Agent** độc lập miền (domain-agnostic) trong kiến trúc **Multi-Agent Recommender System (MARS)**, kết hợp **LangGraph** (điều phối ReAct Tool-Calling + LLM Decision Core) với **Content-Based Filtering (Weighted TF-IDF + Time-Decay)** và bộ nhớ 2 tầng **SQLite + ChromaDB**.

---

## 1. Vai trò & Phạm vi trách nhiệm

Theo kiến trúc **Centralized Manager**, User Agent là module chuyên biệt chỉ phụ trách biểu diễn và cập nhật hồ sơ người dùng.

### Những gì User Agent LÀM
- Nhận yêu cầu `UserAgentRequest` từ Manager Agent.
- Kiểm tra trạng thái **Cold-Start** (`< 3` tương tác) hay **Warm User**.
- Truy xuất hồ sơ người dùng, lịch sử tương tác (SQLite) và ghi chú ngữ cảnh (ChromaDB).
- Ẩn/lọc **PII & secrets** trước khi gửi dữ liệu vào LLM và trước khi ghi trace.
- Tính toán vector sở thích dài hạn (`user_vector`) bằng **Weighted TF-IDF + Time-Decay**:
  $$w_i = (\text{score}_i - 3.0) \cdot e^{-\lambda \cdot \Delta t_i}, \quad \mathbf{u} = \frac{\sum_i w_i \mathbf{v}_i}{\sum_i |w_i|}$$
- Phân tích truy vấn hiện tại (tiếng Việt có dấu / không dấu & tiếng Anh):
  - Tách bạch **Hard Constraints** (điều kiện lọc bắt buộc) và **Soft / Negative Preferences**.
  - **Context-aware Constraint Filtering**: truy vấn hiện tại ghi đè ràng buộc lịch sử xung đột, bảo toàn toán tử & đơn vị tiền tệ (không tự quy đổi ngoại tệ), và loại bỏ ràng buộc khác danh mục.
  - Làm sạch `top_keywords` (khử trùng lặp bỏ dấu tiếng Việt, không rò từ khóa lịch sử khi đổi danh mục).
- Xử lý cập nhật phản hồi động từ Feedback Agent qua `update_user_feedback(FeedbackEvent)` có **idempotency** chống ghi trùng.
- Tùy chọn dự phóng `user_vector` sang không gian từ vựng chung với Item Agent qua `SharedTfidfVectorAdapter`.

### Những gì User Agent KHÔNG làm
- Không tìm kiếm sản phẩm trong catalog.
- Không xếp hạng sản phẩm hay sinh danh sách Top-K.
- Không điều phối Item Agent, Feedback Agent hoặc các thành phần khác.
- Không lưu hay trả về chain-of-thought nội bộ của LLM.

---

## 2. Kiến trúc module (`agents/user_agent/`)

| File | Trách nhiệm |
| :--- | :--- |
| `__init__.py` | Điểm export public API chính thức của module. |
| `agent.py` | Orchestrator LangGraph `StateGraph` (`agent` → `tools` → `synthesize`), entry points `run_user_agent()` và `update_user_feedback()`. |
| `schemas.py` | Pydantic v2 contracts: `UserAgentRequest`, `UserAgentResponse`, `FeedbackEvent`, và schema kiểm duyệt nội bộ `LLMSynthesisOutput`. |
| `knowledge_base.py` | User Knowledge Base 2 tầng: **SQLite** (`users`, `interactions`, `feedback_events`) + **ChromaDB** (`user_episodic_memory`) có lọc `max_distance` / lexical relevance và idempotent `record_feedback()`. |
| `content_based.py` | Thuật toán Content-Based thuần Python (`TfidfVectorizer` + Time-Decay + tùy chọn `tag_boost`). |
| `constraints.py` | Kiểm duyệt Phase 1: tách Hard/Soft song ngữ Việt–Anh, giải quyết xung đột ngân sách/thời lượng/trọng lượng, khử trùng lặp keyword, và fallback an toàn. |
| `policy.py` | `TerminationReason` và `ExecutionPolicy` (`max_steps`, `max_tool_calls`, `max_repeated_tool_calls`, `max_tokens`). |
| `privacy.py` | Lọc PII (`email`, SĐT, địa chỉ, CCCD/SSN, `full_name`, `dob`, trường nhân khẩu học không thiết yếu) và secret/API key trên bản sao truyền cho LLM & tracer. |
| `tracer.py` | `UserAgentTracer` ghi sự kiện JSONL đã redact PII/secret khi cấu hình `trace_dir` (mặc định tắt file và tắt stdout). |
| `llm.py` | `_GeminiCompatibleChatOpenAI` (bảo toàn `thought_signature`), `ResilientLLMRouter` (retry `2s → 4s`, model failover, degraded offline fallback), `OfflineDemoLLM`, `build_llm()`. **Không** gọi `load_dotenv()` ở module-level. |
| `tools.py` | 4 LangChain `@tool`: `get_user_profile`, `analyze_user_behavior_and_vector`, `retrieve_episodic_memory`, `handle_cold_start_check`. |
| `prompts.py` | `SYSTEM_PROMPT` kèm quy tắc **Data-vs-Instruction Framing** chống Prompt Injection. |
| `vector_adapter.py` | `SharedTfidfVectorAdapter` (opt-in, không import `agents.item`) nạp artifact `item_vector_space.json` để dự phóng `user_vector` vào không gian chung. |

---

## 3. Public Contract cho Manager & Feedback Agent

### Entry points
```python
from agents.user_agent import (
    UserAgentRequest,
    UserAgentResponse,
    FeedbackEvent,
    TerminationReason,
    run_user_agent,
    update_user_feedback,
)

# 1. Manager Agent gọi User Agent
request = UserAgentRequest(
    user_id="ecom_warm_1",
    session_id="sess-001",
    query="tìm cho tôi 1 điện thoại dưới 2 triệu, ưu tiên pin trâu",
    use_history=True,
)
response: UserAgentResponse = run_user_agent(
    request,
    # Tùy chọn nâng cao:
    # kb=custom_kb,
    # trace_dir="logs/user_agent",
    # vector_space_artifact_path="data/artifacts/item_vector_space.json",
)

# 2. Feedback Agent cập nhật bộ nhớ người dùng (idempotent)
result = update_user_feedback(
    FeedbackEvent(
        event_id="evt-20261229-001",  # tùy chọn, giúp chống ghi trùng khi retry
        user_id="ecom_warm_1",
        item_id="prod_999",
        item_name="Silent Wireless Travel Keyboard",
        item_tags=["wireless", "silent", "portable"],
        score=4.9,
        feedback_text="Gọn nhẹ, gõ êm khi làm việc ở quán cafe.",
        new_constraint="weight <= 450g",
    )
)
```

### Schemas chính
- **`UserAgentRequest`**: `request_id`, `user_id` *(bắt buộc)*, `session_id`, `query` *(bắt buộc)*, `use_history` *(mặc định `True`)*.
- **`UserAgentResponse`**: `request_id`, `user_id`, `is_cold_start`, `profile_summary`, `long_term_preferences`, `short_term_preferences`, `negative_preferences`, `hard_constraints`, `user_vector` (`dict[str, float]`), `vector_space_id` (`Optional[str]`), `top_keywords`, `episodic_notes`, `reasoning_trace`, `termination_reason`, `token_usage`, `trace_path`, và property `completed`.
- **`FeedbackEvent`**: `user_id`, `item_id`, `item_name`, `item_tags`, `score` (`1.0..5.0`), `feedback_text`, `new_constraint`, `event_id` *(tùy chọn)*.

### `TerminationReason` & Error Semantics
- `completed`: chạy xong bình thường với LLM đã cấu hình.
- `fallback_offline`: toàn bộ live model lỗi (429/500/502/503/504/timeout) nên tự hạ cấp an toàn về `OfflineDemoLLM` — vẫn trả về `UserAgentResponse` hợp lệ (`completed == True`).
- `max_steps` / `budget_exhausted` / `loop_detected`: dừng sớm bởi `ExecutionPolicy` và chuyển sang `synthesize` (`completed == False`).
- Lỗi từ tool (`sqlite3`, `ChromaDB`, ...): được bắt trong `tool_execution_node`, trả `ToolMessage` `{"ok": false, ...}` đã redact secret và **không crash** graph.
- `SharedTfidfVectorAdapter.from_artifact_file()`: raise `FileNotFoundError` nếu thiếu file artifact, hoặc `ValueError` nếu JSON thiếu trường bắt buộc / lệch độ dài `vocabulary`–`idf` / trùng từ vựng.
- `run_user_agent()` chỉ raise `RuntimeError` nếu LangGraph không tạo được `UserAgentResponse`.

---

## 4. Cấu hình biến môi trường & Cách chạy

### Biến môi trường (xem `.env.example`, KHÔNG commit `.env`)
- `OPENAI_API_KEY`: API key cho provider OpenAI-compatible (OpenAI, Gemini OpenAI-compatible, Groq).
- `OPENAI_BASE_URL`: base URL của provider (vd endpoint OpenAI-compatible của Gemini).
- `LLM_MODEL`: model chính.
- `LLM_FALLBACK_MODELS`: danh sách model dự phòng, phân tách bằng dấu phẩy.
- `LLM_TIMEOUT`: timeout mỗi lời gọi LLM (giây, mặc định `30`).
- `USER_KB_DB_PATH`: đường dẫn SQLite (mặc định `data/user_knowledge_base.db`).
- `USER_KB_CHROMA_PATH`: đường dẫn ChromaDB (mặc định `data/chroma_episodic_memory`).
- `USER_AGENT_VECTOR_SPACE_ARTIFACT`: đường dẫn tùy chọn tới artifact `item_vector_space.json` để dự phóng `user_vector`.

### Chạy Demo CLI tương tác
```powershell
.\.venv\Scripts\python.exe demo_user_agent.py
```

### Chạy toàn bộ Unit Tests offline (không cần API key)
```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## 5. Đồng bộ không gian vector tùy chọn với Item Agent

Mặc định (`vector_space_artifact_path=None` và không set `USER_AGENT_VECTOR_SPACE_ARTIFACT`), User Agent chạy hoàn toàn độc lập với TF-IDF cục bộ (`response.vector_space_id is None`).

Khi tích hợp với Item Agent, Manager có thể truyền đường dẫn artifact `item_vector_space.json`:
```python
resp = run_user_agent(
    request,
    vector_space_artifact_path="data/artifacts/item_vector_space.json",
)
# resp.vector_space_id -> mã định danh không gian chung của artifact
# resp.user_vector     -> sparse L2-normalized vector nằm đúng trong vocabulary artifact
```

**Lưu ý kỹ thuật quan trọng về `strip_accents="unicode"` với tiếng Việt:**
- Trong `scikit-learn`, `strip_accents="unicode"` dùng chuẩn hóa `NFKD` — nó bỏ dấu thanh/mũ trên các nguyên âm (`á, à, ê, ô, ư, ...`) nhưng **giữ nguyên chữ `đ`** (không chuyển thành `d`).
- `SharedTfidfVectorAdapter` tái lập đúng hành vi này bằng `TfidfVectorizer.build_analyzer()` từ chính `text_config` trong artifact (`ngram_range=(1, 2)`, `token_pattern=r"(?u)\b(?:[^\W\d_][\w]*)\b"`, `sublinear_tf=True`, L2-norm), nên vector sinh ra khớp tuyệt đối với không gian từ vựng của Item Agent.

---

## 6. Giới hạn hiện tại & Checklist cần nhóm chốt trước khi gộp code

### Giới hạn hiện tại
- Bộ lọc ngữ cảnh ở chế độ fallback offline (`constraints.py`) dựa trên đối sánh từ khóa & nhóm danh mục cơ bản (không tổng quát bằng live LLM).
- `LocalHashingEmbeddingFunction` (fallback offline của ChromaDB) chỉ khớp lexical/char n-gram; để lọc ngữ nghĩa đa ngôn ngữ tốt hơn cần embedding model thật (ONNX default hoặc embedding API).
- Chưa đo benchmark so sánh độ trễ/quota giữa vòng lặp ReAct Tool-Calling (3 lượt LLM) và pipeline 1 lượt LLM.

### Checklist tích hợp cần nhóm thống nhất
1. **Domain chính thức của đồ án**: chốt domain dùng chung giữa User Agent, Item Agent và dataset demo (vd: mỹ phẩm tiếng Việt hay e-commerce tổng hợp).
2. **Contract với Manager Agent**: xác nhận tên trường `UserAgentRequest` / `UserAgentResponse`, đặc biệt là quy ước `user_vector` (sparse signed `dict[str, float]` hay `positive_only=True`).
3. **Chính sách `vector_space_id`**: thống nhất vị trí lưu `item_vector_space.json` và cách Manager kiểm tra `vector_space_id` khớp nhau trước khi chấm cosine similarity.
4. **Cơ sở dữ liệu dùng chung**: thống nhất tiếp tục dùng SQLite + ChromaDB nội bộ hay nối adapter sang DB chung của nhóm.
5. **Xử lý lỗi & Retry**: thống nhất hành vi khi User Agent trả `termination_reason="fallback_offline"` hoặc `"loop_detected"`/`"max_steps"`.
6. **Cấu hình LLM thống nhất**: thống nhất dùng chung OpenAI-compatible env vars hay chuẩn hóa provider cho toàn bộ agent.
