# Báo cáo kỹ thuật: Từ AI Agent (`Model + Harness`), Kiến trúc Multi-Agent đến Hệ thống Gợi ý MAS-RS

> **Phạm vi triển khai trong báo cáo:** Tài liệu trình bày nền tảng lý thuyết và chuyển thể trực tiếp từ quá trình xây dựng hai agent **`Interpreter`** và **`Responder`** trên nhánh `Hieu_v2` (thuộc kiến trúc hệ thống tư vấn đa tác tử **MAS-RS** của nhóm), sử dụng LangGraph, LangChain và Gemini API qua OpenAI-compatible endpoint.

---

## Mục lục

1. [Agent là gì? Góc nhìn `Agent = Model + Harness`](#1-agent-là-gì-góc-nhìn-agent--model--harness)
2. [Phân tích sâu: `Model` và `Harness`](#2-phân-tích-sâu-model-và-harness)
3. [Tổng hợp lại khái niệm Agent](#3-tổng-hợp-lại-khái-niệm-agent)
4. [Áp dụng thực tế vào 2 Agent đã triển khai: `Interpreter` và `Responder`](#4-áp-dụng-thực-tế-vào-2-agent-đã-triển-khai-interpreter-và-responder)
5. [Từ Agent đơn lẻ đến Kiến trúc Multi-Agent (MAS)](#5-từ-agent-đơn-lẻ-đến-kiến-trúc-multi-agent-mas)
6. [Recommendation System (RS) và thuật toán Content-Based Filtering](#6-recommendation-system-rs-và-thuật-toán-content-based-filtering)
7. [Kết hợp RS + Agent thành hệ thống MAS-RS hoàn chỉnh](#7-kết-hợp-rs--agent-thành-hệ-thống-mas-rs-hoàn-chỉnh)
8. [Tổng kết & Kết quả kiểm thử hiện tại](#8-tổng-kết--kết-quả-kiểm-thử-hiện-tại)

---

## 1. Agent là gì? Góc nhìn `Agent = Model + Harness`

Trong kỹ thuật phần mềm AI hiện đại, một **LLM (Large Language Model)** đứng một mình **chưa phải là một Agent**. Mô hình ngôn ngữ thuần túy chỉ làm một việc: nhận chuỗi token đầu vào và dự đoán xác suất chuỗi token đầu ra. Nó không biết trạng thái hệ thống, không có bộ nhớ bền vững giữa các lượt, không tự kiểm tra dữ liệu đầu ra có hợp lệ hay không, và cũng không thể tự bảo vệ hệ thống khi gặp lỗi mạng hay dữ liệu bẩn.

Để biến một mô hình ngôn ngữ thành một **AI Agent** có thể hoạt động ổn định trong sản phẩm thực tế, ta tiếp cận theo công thức cốt lõi:

$$\text{Agent} = \text{Model} + \text{Harness}$$

Trong đó:
- **Model** đóng vai trò **bộ não suy luận**: hiểu ngôn ngữ tự nhiên, trích xuất ngữ nghĩa, suy luận logic và sinh văn bản linh hoạt.
- **Harness** đóng vai trò **bộ khung kỹ thuật (vỏ bọc thực thi)**: định nghĩa hợp đồng dữ liệu (input/output schema), cung cấp ngữ cảnh đúng thời điểm, ép cấu trúc đầu ra, kiểm tra hợp lệ, xử lý lỗi/dự phòng, kiểm chứng tính trung thực (grounding) và kết nối Agent với phần còn lại của hệ thống.

```mermaid
flowchart LR
    In["Dữ liệu đầu vào / State"] --> H1["Harness: Tiền xử lý & Context"]
    H1 --> M["Model: Suy luận & Sinh đầu ra"]
    M --> H2["Harness: Validate, Guardrails & Grounding"]
    H2 --> Out["Đầu ra chuẩn hóa / State cập nhật"]
```

Cách tách bạch `Model` và `Harness` mang lại 3 lợi ích lớn khi làm đồ án và triển khai thực tế:
1. **Dễ thay đổi model:** Có thể đổi giữa `gemini-3.8-flash`, `gemini-3.5-flash-lite`, OpenAI hoặc model local mà không phải viết lại logic nghiệp vụ.
2. **Dễ kiểm soát chất lượng:** Những quy tắc cứng (miền giá trị, chống bịa ID sản phẩm, giới hạn số lượng gợi ý) được đảm bảo bằng code xác định trong `Harness` thay vì "cầu nguyện" LLM nghe lời.
3. **Dễ kiểm thử độc lập:** Có thể thay `Model` thật bằng mock LLM để chạy unit test nhanh, ổn định và không tốn chi phí API.

---

## 2. Phân tích sâu: `Model` và `Harness`

### 2.1. `Model` là gì? Bên trong gồm những gì?

`Model` (trong bài toán này là mô hình ngôn ngữ lớn — **LLM**) là một mạng nơ-ron học sâu dựa trên kiến trúc **Transformer**, được huấn luyện trước (pre-training) trên lượng lớn văn bản và tinh chỉnh theo chỉ dẫn (instruction tuning / RLHF) để giải quyết các tác vụ ngôn ngữ tổng quát.

Xét ở góc độ xây dựng ứng dụng Agent, những đặc tính quan trọng nhất của `Model` là:

| Đặc tính | Ý nghĩa đối với hệ thống Agent |
|---|---|
| **Sinh token xác suất** | Cùng một input (nhất là khi `temperature > 0`) có thể sinh các output hơi khác nhau → cần schema và validator để kiểm soát. |
| **Phi trạng thái (Stateless)** | Model không tự nhớ lượt chat trước; muốn giải tham chiếu *"cái thứ 2"*, hệ thống phải truyền lại lịch sử hội thoại và danh sách sản phẩm đã hiển thị. |
| **Hiểu ngữ nghĩa & song ngữ mạnh** | Rất giỏi hiểu tiếng Việt tự nhiên (kể cả không dấu), suy ra ý định ẩn, chuyển đổi từ nhu cầu người dùng sang truy vấn tiếng Anh cho catalog. |
| **Cửa sổ ngữ cảnh hữu hạn (Context Window)** | Không nên nhồi toàn bộ lịch sử chat hay cả catalog thô vào prompt vì tốn chi phí, chậm và giảm độ tập trung. |
| **Nguy cơ ảo giác (Hallucination)** | Có thể tự bịa giá tiền, công dụng, mã sản phẩm hoặc thông tin không có trong dữ liệu thực tế nếu không bị ràng buộc và kiểm chứng. |
| **Phụ thuộc hạ tầng mạng/API** | Có thể gặp timeout, rate limit, lỗi parse JSON hoặc đổi phiên bản model (ví dụ `gemini-2.5-flash` bị Google ngừng/deprecated từ 02/11/2026). |

Trong dự án hiện tại, nhóm cấu hình `Model` theo hướng **OpenAI-compatible endpoint** của Gemini (mặc định `gemini-3.8-flash`), và điều chỉnh tham số **`temperature`** theo đúng vai trò từng Agent:
- Nhiệm vụ phân tích / trích xuất cấu trúc (`Interpreter`): `temperature = 0.0` để đầu ra ổn định, nhất quán, ít sáng tạo thừa.
- Nhiệm vụ diễn đạt câu trả lời tự nhiên (`Responder`): `temperature = 0.4` để câu văn tự nhiên, thân thiện hơn nhưng vẫn đủ chặt chẽ để bám dữ liệu.

### 2.2. `Harness` là gì? Bên trong gồm những gì?

`Harness` (khung thực thi / dây cương điều khiển) là toàn bộ **lớp phần mềm xác định (deterministic software layer)** bao quanh `Model`, giúp `Model` hoạt động an toàn, đúng vai trò, đúng định dạng và kết nối mượt mà vào hệ thống lớn.

Bên trong một `Harness` đầy đủ thường gồm **8 lớp thành phần** sau:

1. **Contract & Schema Layer (Hợp đồng dữ liệu)**
   - Định nghĩa rõ đầu vào và đầu ra bằng kiểu dữ liệu chặt chẽ (trong Python thường dùng **Pydantic `BaseModel`**).
   - Quy định rõ kiểu dữ liệu, giá trị hợp lệ (`Literal`, `ge`/`le`), trường bắt buộc/tùy chọn và mô tả field (`Field(description=...)`) để vừa làm tài liệu cho nhóm, vừa làm JSON Schema hướng dẫn LLM.
2. **Prompt & Context Engineering Layer (Kỹ thuật ngữ cảnh)**
   - Tách prompt hệ thống (`SystemMessage`) khỏi dữ liệu động của lượt chat (`HumanMessage`).
   - Tiêm ngữ cảnh cần thiết (thông tin domain, lịch sử hội thoại đã cắt theo `history_window`, danh sách sản phẩm lượt trước đã rút gọn).
   - Dùng **few-shot examples** và quy tắc rõ ràng để định hướng hành vi model.
3. **LLM Adapter & Configuration Layer (Cấu hình & Kết nối mô hình)**
   - Đọc cấu hình từ biến môi trường (`.env`) như API key, base URL, tên model, temperature, timeout, số lần retry.
   - Hỗ trợ **Dependency Injection** (truyền `BaseChatModel` từ bên ngoài vào constructor) để tách logic Agent khỏi nhà cung cấp cụ thể.
4. **Structured Output & Parsing Pipeline (Ép cấu trúc & Giải mã)**
   - Ưu tiên cơ chế structured output gốc (`with_structured_output(..., method="json_schema")`).
   - Nếu endpoint/model lỗi với JSON Schema nghiêm ngặt, có tầng dự phòng: gọi model bình thường → bóc tách JSON từ markdown fence (` ```json ... ``` `) → validate lại bằng Pydantic.
5. **Fast-Path & Routing Layer (Đường tắt xác định)**
   - Không phải trường hợp nào cũng cần gọi LLM. Các tình huống rõ ràng (input rỗng, lỗi hệ thống, không tìm thấy kết quả, chỉ cần liệt kê câu hỏi làm rõ) có thể xử lý bằng code thuần: nhanh hơn, rẻ hơn và loại bỏ hoàn toàn rủi ro hallucination.
6. **Guardrails & Post-Validation Layer (Rào chắn hậu kiểm)**
   - Dùng code xác định để làm sạch và bảo vệ các ràng buộc nghiệp vụ sau khi model trả kết quả: clamp giá trị vượt biên, đảo khoảng giá nếu bị ngược, loại bỏ phần tử trùng, kiểm chứng ID sản phẩm có tồn tại thật (grounding verification).
7. **Error Handling & Graceful Fallback (Xử lý lỗi & Thoái lui an toàn)**
   - Khi API timeout, mất mạng hoặc model trả output rỗng/hỏng, Agent **không được làm sập cả pipeline** và **không được lộ stack trace** ra cho người dùng. Thay vào đó, trả về object fallback hợp lệ kèm cờ theo dõi (`used_fallback=True`, `fallback_reason=...`).
8. **Integration Adapter, Observability & Testing Harness (Tích hợp, Quan sát & Kiểm thử)**
   - Adapter đóng gói Agent thành hàm node tương thích với bộ điều phối (như **LangGraph**).
   - Ghi log (`logging`) và trường tóm tắt (`reasoning_summary`, `grounding_verified`, `ungrounded_item_ids`) để debug và giám sát.
   - Bộ unit test (`pytest`) với Fake LLM kiểm tra mọi nhánh logic mà không cần gọi API thật.

---

## 3. Tổng hợp lại khái niệm Agent

Kết hợp hai phần trên, có thể định nghĩa tổng hợp một cách đầy đủ:

> **AI Agent** là một đơn vị phần mềm tự chủ có mục tiêu rõ ràng, được cấu thành từ **một mô hình suy luận (`Model`)** đặt bên trong **một khung thực thi xác định (`Harness`)**. `Model` đảm nhận năng lực hiểu ngôn ngữ, trích xuất ý nghĩa, suy luận linh hoạt và sinh phản hồi; còn `Harness` đảm nhận vai trò cung cấp ngữ cảnh, ép hợp đồng dữ liệu, thực thi rào chắn an toàn, kiểm chứng tính xác thực, chịu lỗi và kết nối Agent với công cụ/trạng thái của hệ thống.

Nói ngắn gọn theo góc nhìn kỹ sư:
- **Chỉ có `Model`** → Demo chat vui mắt, khó kiểm soát định dạng, dễ bịa thông tin, khó ghép nhóm.
- **Chỉ có `Harness`** → Code cứng nhắc (rule-based), không hiểu tốt ngôn ngữ tự nhiên đa dạng của người dùng.
- **`Model` + `Harness` = `Agent`** → Vừa **thông minh & linh hoạt** nhờ LLM, vừa **đáng tin cậy, có cấu trúc, kiểm thử được và an toàn khi vận hành thực tế**.

---

## 4. Áp dụng thực tế vào 2 Agent đã triển khai: `Interpreter` và `Responder`

Trong nhánh `Hieu_v2`, hai agent được đặt tách biệt trong `agents/interpreter/` và `agents/responder/` để tránh conflict với phần việc của các thành viên khác. Cả hai đều tuân thủ chặt chẽ kiến trúc **`Agent = Model + Harness`** với cấu trúc file đồng nhất: `schemas.py`, `llm.py`, `prompts.py`, `agent.py`, `node.py`, `__init__.py`.

### 4.1. Agent 1: `Interpreter` (`agents/interpreter/`)

**Vai trò trong hệ thống:** Nằm ở cửa vào (`User → Interpreter → Manager`). Chuyển câu chat tự nhiên (và bối cảnh hội thoại) thành một yêu cầu có cấu trúc (`InterpretedRequest`) để `Manager` biết người dùng muốn gì và nên điều phối tới những agent nào. `Interpreter` **không** tự truy vấn cơ sở dữ liệu sản phẩm và **không** tự trả lời người dùng.

```mermaid
flowchart TD
    U["User message + chat_history + last_recommended_items"] --> FP{"Input rỗng?"}
    FP -- "Có (Fast-path)" --> C["Trả ngay intent=clarify (không gọi LLM)"]
    FP -- "Không" --> PB["build_interpreter_messages (System + Context Payload)"]
    PB --> S1["Model Strategy 1: with_structured_output(json_schema)"]
    S1 -- "Lỗi" --> S2["Model Strategy 2: raw invoke + _extract_json_object + Pydantic"]
    S2 -- "Lỗi hoàn toàn" --> FB["_build_fallback (used_fallback=True)"]
    S1 -- "OK" --> G["_sanitize_result (Guardrails & Defaults)"]
    S2 -- "OK" --> G
    G --> OUT["InterpretedRequest gửi Manager"]
    FB --> OUT
    C --> OUT
```

**Bảng ánh xạ `Model + Harness` đã áp dụng trong `Interpreter`:**

| Thành phần lý thuyết | Áp dụng cụ thể trong `agents/interpreter/` |
|---|---|
| **`Model`** | `llm.py` (`build_gemini_chat_model`): Kết nối Gemini (`gemini-3.8-flash`) qua OpenAI-compatible endpoint (`ChatOpenAI`), đọc `.env` (`GEMINI_*` / `OPENAI_*` / fallback `API_KEY`, `BASE_URL`, `MODEL`), mặc định **`temperature = 0.0`**, `timeout = 30s`, `max_retries = 2`. |
| **Contract & Schema** | `schemas.py`: `InterpreterInput`, `InterpretedRequest`, `DomainContext` (có sẵn preset `ALL_BEAUTY_DOMAIN` nhưng thiết kế tổng quát cho mọi domain), `QueryFilters`, `CustomFilter` (`{key, operator, value}`), `FeedbackSignal`, `ReferenceResolution`, `ChatMessage`. Thêm `@field_validator("confidence", mode="before")` (`_clamp_confidence`) tự kẹp `confidence` về `[0.0, 1.0]` ngay khi parse. |
| **Prompt & Context** | `prompts.py` (`INTERPRETER_SYSTEM_TEMPLATE`, `build_interpreter_messages`): Định nghĩa rõ 7 intent (`recommend`, `compare`, `ask_detail`, `feedback`, `clarify`, `chitchat`, `out_of_scope`); quy tắc song ngữ Việt/Anh (`rewritten_query` giữ ngôn ngữ user, `search_query` chuyển sang ngôn ngữ catalog để tìm kiếm hiệu quả); trích xuất ràng buộc tích cực/phủ định; giải tham chiếu dựa trên `last_recommended_items`; gợi ý `routing_hints` khớp sơ đồ nhóm (`user_agent`, `item_agent`, `domain_agent`, `searcher`, `tools`, `feedback_agent`, `goal_planner`); kèm 4 few-shot examples. Cắt lịch sử theo `history_window` (mặc định 6 lượt) và rút gọn thông tin item để tránh phình prompt. |
| **Fast-Path** | `agent.py` (`run`): Tin nhắn rỗng/chỉ khoảng trắng lập tức trả `intent="clarify"`, `needs_clarification=True` và câu hỏi mặc định mà không tốn lượt gọi LLM. |
| **Structured Output & Parsing** | `agent.py` (`_invoke_llm`): Thử `with_structured_output(InterpretedRequest, method="json_schema")` trước; nếu lỗi thì gọi `llm.invoke(...)` → bóc tách JSON bằng `_extract_json_object` (strip markdown fence) → bù trường mặc định còn thiếu → validate lại bằng `InterpretedRequest.model_validate`. |
| **Guardrails & Post-Validation** | `agent.py` (`_sanitize_result`): Giữ nguyên `raw_query`; đảm bảo `search_query` không rỗng với các intent tìm kiếm và rỗng với `chitchat`/`out_of_scope`; clamp `top_k` vào `[1, max_top_k]`, `min_rating` vào `[0, 5]`, `confidence` vào `[0, 1]`; tự hoán đổi nếu `price_min > price_max`; tự gán currency mặc định nếu có giá; loại bỏ trùng lặp (`_dedupe_strings`); đảm bảo có `feedback_signal` khi `intent == "feedback"`; đồng bộ `needs_clarification` và `clarifying_questions`; điền `routing_hints` mặc định theo intent nếu model bỏ trống. |
| **Graceful Fallback** | `agent.py` (`_build_fallback`): Khi LLM lỗi hoàn toàn, dùng hàm nhận diện ngôn ngữ nhẹ `detect_language` (heuristic dấu tiếng Việt + từ khóa không dấu) và trả `InterpretedRequest` an toàn (`intent="recommend"`, `search_query=raw_query`, `routing_hints=["user_agent", "item_agent"]`, `confidence=0.3`, `used_fallback=True`, `fallback_reason=...`). |
| **Adapter tích hợp** | `node.py` (`make_interpreter_node`): Đóng gói `InterpreterAgent` thành node LangGraph nhận/trả `dict` state; hỗ trợ cả `state["user_message"]` lẫn `state["messages"]` (chuẩn `MessagesState`). |
| **Testing Harness** | `tests/test_interpreter.py` (8 unit test với `FakeLLM`): kiểm thử nhận diện ngôn ngữ, fast-path input rỗng, guardrails filter/giá/top_k/confidence, `feedback_signal`, fallback bóc JSON từ markdown fence, hard fallback khi lỗi mạng, adapter LangGraph và cắt `history_window`. |

---

### 4.2. Agent 2: `Responder` (`agents/responder/`)

**Vai trò trong hệ thống:** Nằm ở cửa ra (`Manager → Responder → User`). Tổng hợp toàn bộ kết quả đã được `Manager` thu thập (danh sách sản phẩm xếp hạng, lý do/evidence, ghi chú từ `Domain-Specific Agent`, `Searcher`, `Tools`, góp ý từ `Reflector`, tóm tắt phản hồi từ `Feedback Agent`, hoặc thông báo lỗi) thành câu trả lời Markdown tự nhiên, đúng ngôn ngữ người dùng và **tuyệt đối bám sát dữ liệu thật**. `Responder` **không** tự xếp hạng lại và **không** được tự bịa thông tin.

```mermaid
flowchart TD
    M["ResponderInput từ Manager"] --> Mode["_determine_mode()"]
    Mode --> Simple{"Mode đơn giản?<br/>(error / clarification / no_results)"}
    Simple -- "Có (Zero-LLM)" --> Det["_build_deterministic_output()"]
    Simple -- "Không" --> PB["build_responder_messages()"]
    PB --> S1["Model Strategy 1: with_structured_output(DraftedResponse)"]
    S1 -- "Lỗi" --> S2["Model Strategy 2: raw invoke -> JSON hoặc plain text"]
    S2 -- "Lỗi hoàn toàn" --> FB["Deterministic Markdown Fallback (used_fallback=True)"]
    S1 -- "OK" --> V["_verify_grounding()<br/>Lọc ID hợp lệ & phát hiện ungrounded_item_ids"]
    S2 -- "OK" --> V
    V --> OUT["ResponderOutput (message + display_items + followups)"]
    Det --> OUT
    FB --> OUT
```

**Bảng ánh xạ `Model + Harness` đã áp dụng trong `Responder`:**

| Thành phần lý thuyết | Áp dụng cụ thể trong `agents/responder/` |
|---|---|
| **`Model`** | `llm.py` (`build_gemini_chat_model`): Dùng chung cấu hình Gemini OpenAI-compatible endpoint (`gemini-3.8-flash`), mặc định **`temperature = 0.4`** để diễn đạt tự nhiên, mượt mà hơn so với `Interpreter`. |
| **Contract & Schema** | `schemas.py`: `RecommendedItem` (linh hoạt theo domain nhờ `attributes: dict[str, Any]` và `metadata: dict[str, Any]`, có `to_prompt_dict()` để lược bỏ trường nội bộ nặng trước khi đưa vào prompt), `DraftedResponse` (schema gọn cho LLM: `message`, `referenced_item_ids`, `suggested_followups`), `ResponderInput`, `ResponderOutput` (gồm cả `display_items`, `grounding_verified`, `ungrounded_item_ids`, `used_fallback`). |
| **Prompt & Context** | `prompts.py` (`RESPONDER_SYSTEM_TEMPLATE`, `build_responder_messages`): Đặt **luật chống hallucination lên đầu** (chỉ được nêu giá, thương hiệu, rating, thành phần, URL có mặt trong JSON; thiếu thông tin phải nói rõ là chưa có; không lộ tên agent nội bộ như "Manager", "Reflector", "Item Agent"); chỉ dẫn format riêng cho 9 `ResponseMode` (`recommendation`, `comparison`, `detail`, `feedback_ack`, `clarification`, `chitchat`, `out_of_scope`, `no_results`, `error`); yêu cầu trả đúng ngôn ngữ (`vi` / `en`) và đề xuất 2–3 câu hỏi gợi ý tiếp theo. |
| **Mode Routing & Zero-LLM Fast-Path** | `agent.py` (`_determine_mode` + `_SIMPLE_ZERO_LLM_MODES`): Xác định mode theo thứ tự ưu tiên rõ ràng; mặc định xử lý **không cần LLM** với 3 mode `error`, `clarification`, `no_results` → phản hồi tức thì, không tốn token, không bao giờ lộ lỗi kỹ thuật nội bộ hay stack trace. (Có cờ `use_llm_for_simple_modes=True` nếu muốn bật LLM sau này.) |
| **Structured Output & Parsing** | `agent.py` (`_invoke_llm`): Thử `with_structured_output(DraftedResponse, method="json_schema")` → nếu lỗi thì raw invoke → bóc tách JSON → nếu vẫn là văn bản thuần thì tự gói thành `DraftedResponse` và quét các `item_id`/tên sản phẩm được nhắc đến trong văn bản. |
| **Grounding Verification (Kiểm chứng chống bịa)** | `agent.py` (`_verify_grounding`): Đối chiếu toàn bộ `referenced_item_ids` model trả về với tập `item_id` hợp lệ từ `Manager`. Mọi ID lạ bị tách vào `ungrounded_item_ids`, hạ cờ `grounding_verified = False` và ghi log cảnh báo. `display_items` (để UI hiển thị thẻ sản phẩm) **chỉ** chứa các item hợp lệ. |
| **Graceful Fallback** | `agent.py` (`_build_deterministic_output`): Nếu LLM chết hoặc trả nội dung rỗng, tự dựng câu trả lời Markdown gọn gàng trực tiếp từ dữ liệu thật của `recommended_items` (tiêu đề, thương hiệu, giá qua `_format_price`, rating, lý do/evidence), đặt `used_fallback=True`, `grounding_verified=True`. |
| **Adapter tích hợp** | `node.py` (`make_responder_node`): Tự chuẩn hóa dữ liệu state kể cả khi các agent khác đặt tên key hơi khác (`id` → `item_id`, `name` → `title`, `interpreted_request` dạng dict hoặc Pydantic model) và trả cả `response` (object đầy đủ) lẫn `final_answer` (chuỗi Markdown cho UI). |
| **Testing Harness** | `tests/test_responder.py` (7 unit test với `FakeLLM`): kiểm thử deterministic `error` (không lộ lỗi nội bộ), `clarification`, `no_results`, phát hiện `ITEM_FAKE` (`grounding_verified=False`), fallback Markdown khi LLM lỗi, fallback plain-text và chuẩn hóa state trong LangGraph node. |

---

## 5. Từ Agent đơn lẻ đến Kiến trúc Multi-Agent (MAS)

### 5.1. Tại sao một Agent đơn lẻ không đủ?

Nếu dồn tất cả công việc tư vấn (hiểu ý định, phân tích hồ sơ người dùng, tìm sản phẩm trong DB, tra cứu web, tính toán so sánh, cập nhật phản hồi, tự phản biện kết quả và soạn câu trả lời) vào **một agent duy nhất (monolithic agent)**, hệ thống sẽ sớm gặp các vấn đề nghiêm trọng:
- **Quá tải ngữ cảnh (Context Bloat):** System prompt trở nên khổng lồ với hàng chục quy tắc xung đột lẫn nhau, làm LLM dễ quên ràng buộc.
- **Khó chuyên môn hóa cấu hình:** Phân tích ý định cần `temperature = 0.0` và schema chặt; trả lời tự nhiên cần `temperature = 0.4`; tra cứu sản phẩm cần truy cập DB/vector store chính xác.
- **Khó mở rộng và làm việc nhóm:** Nhiều thành viên cùng sửa chung một file/prompt rất dễ gây xung đột và lỗi dây chuyền.
- **Rủi ro sai sót và ảo giác cao:** Không có lớp tách biệt giữa dữ liệu thật (retrieval/ranking) và sinh văn bản, cũng không có bước kiểm tra chéo (`Reflector`).
- **Khó kiểm thử & gỡ lỗi:** Khi câu trả lời sai, khó biết lỗi nằm ở khâu hiểu câu hỏi, khâu tìm kiếm sản phẩm hay khâu diễn đạt.

### 5.2. Lý thuyết kiến trúc Multi-Agent System (MAS)

**Multi-Agent System (MAS)** là hệ thống gồm nhiều agent chuyên biệt phối hợp với nhau thông qua giao thức/hợp đồng dữ liệu chung để giải quyết một bài toán lớn mà một agent đơn lẻ khó làm tốt.

Một số **mẫu điều phối (orchestration patterns)** phổ biến trong MAS:
1. **Sequential Pipeline (Chuỗi tuần tự):** Output của agent trước là input của agent sau (ví dụ: `Interpreter → Retrieval → Responder`). Đơn giản, dễ kiểm soát nhưng kém linh hoạt với câu hỏi phức tạp.
2. **Manager / Orchestrator–Worker (Trung tâm điều phối):** Một agent trung tâm (`Manager`) nhận yêu cầu đã chuẩn hóa, lập kế hoạch và chọn gọi đúng những worker chuyên môn cần thiết rồi tổng hợp kết quả.
3. **Reflective / Feedback Loop (Vòng lặp phản biện & học hỏi):** Kết quả trung gian được `Reflector` đánh giá lại (đủ phù hợp chưa? có vi phạm ràng buộc không?) để điều chỉnh trước khi trả lời; phản hồi của người dùng được `Feedback Agent` lưu lại cho các lượt sau.
4. **Stateful Graph (Đồ thị trạng thái — như LangGraph):** Toàn bộ hệ thống được biểu diễn thành các **node** (mỗi node là một agent/tool) chia sẻ một **state** thống nhất và các **edge** (kể cả rẽ nhánh có điều kiện và vòng lặp).

### 5.3. Ánh xạ vào kiến trúc Multi-Agent của nhóm

Hệ thống của nhóm kết hợp **Sequential Gateway** ở hai đầu (`Interpreter` ở đầu vào, `Responder` ở đầu ra) với **Manager–Worker + Feedback/Reflection Loop** ở phần lõi:

```mermaid
flowchart LR
    U["User"] --> I["Interpreter"]
    I --> M["Manager"]
    M --> FB["Feedback Agent"]
    FB --> UKB[("User Knowledge Base")]
    M <--> UA["User Agent"]
    UA <--> UKB
    M <--> IA["Item Agent"]
    IA <--> IKB[("Item Knowledge Base")]
    M <--> DA["Domain-Specific Agent"]
    M <--> S["Searcher"]
    S <--> NET["Internet"]
    M <--> T["Tools"]
    M <--> GP["Goal Planner"]
    M <--> RF["Reflector"]
    M --> R["Responder"]
    R --> U
```

Vai trò từng nhóm thành phần trong kiến trúc này:
- **Tầng giao tiếp biên (`Interpreter`, `Responder`):** Cách ly `Manager` khỏi văn bản thô nhiễu của người dùng và cách ly người dùng khỏi dữ liệu JSON/trạng thái nội bộ phức tạp.
- **Tầng điều phối trung tâm (`Manager`, `Goal Planner`, `Reflector`):** Hiểu mục tiêu tổng thể, phân rã yêu cầu nhiều bước, chọn lọc agent cần gọi và tự kiểm tra chất lượng kết quả trước khi xuất.
- **Tầng tri thức & tác vụ chuyên biệt (`User Agent`, `Item Agent`, `Domain-Specific Agent`, `Searcher`, `Tools`, `Feedback Agent`):** Kết nối tri thức người dùng, kho sản phẩm, luật chuyên ngành, dữ liệu web thời gian thực, công cụ tính toán và cơ chế cập nhật hồ sơ từ phản hồi.

---

## 6. Recommendation System (RS) và thuật toán Content-Based Filtering

### 6.1. Tổng quan Recommendation System (RS)

**Recommendation System (Hệ thống gợi ý)** là hệ thống dự đoán mức độ phù hợp (điểm liên quan / preference score) của một tập sản phẩm (*items*) đối với một người dùng (*user*) cụ thể trong một ngữ cảnh (*context*) nhất định, từ đó xếp hạng và đề xuất danh sách *Top-K* sản phẩm phù hợp nhất.

Ba hướng tiếp cận kinh điển của RS gồm:

| Hướng tiếp cận | Ý tưởng cốt lõi | Ưu điểm | Hạn chế |
|---|---|---|---|
| **Content-Based Filtering** | Gợi ý item có đặc trưng nội dung giống với nhu cầu hoặc item user đã thích | Giải quyết tốt *cold-start item*, hoạt động được khi ít user, dễ giải thích lý do gợi ý | Dễ lặp lại sở thích cũ (*filter bubble*), phụ thuộc chất lượng mô tả sản phẩm |
| **Collaborative Filtering (CF)** | Gợi ý dựa trên hành vi của những người dùng tương tự (*user–item interaction matrix*) | Khám phá được sở thích bất ngờ (serendipity) không cần phân tích nội dung sâu | Bị *cold-start* cho user/item mới, cần dữ liệu tương tác đủ lớn |
| **Hybrid RS** | Kết hợp Content-Based + Collaborative (hoặc thêm reranking theo ngữ cảnh) | Cân bằng độ chính xác, độ phủ và tính giải thích | Phức tạp hơn khi triển khai và bảo trì |

### 6.2. Thuật toán Content-Based Filtering

Trong **Content-Based Filtering**, mỗi sản phẩm $i$ và nhu cầu/hồ sơ người dùng $u$ đều được biểu diễn thành vector trong cùng một không gian đặc trưng (thông qua metadata có cấu trúc như *category, brand, price, attributes* và biểu diễn văn bản như **TF-IDF** hoặc **vector embedding** lưu trong vector database như ChromaDB).

#### Bước 1: Trọng số hóa từ khóa với TF-IDF (nền tảng từ bản v1 của nhóm)
Với mỗi từ/cụm từ $t$ (unigram, bigram) trong mô tả tài liệu $d$ thuộc tập catalog $D$:

$$\text{TF-IDF}(t, d, D) = \text{tf}(t, d) \times \log\left(\frac{|D| + 1}{\text{df}(t) + 1}\right) + 1$$

*(Có thể áp dụng `sublinear_tf` với $1 + \log(\text{tf})$ để giảm ảnh hưởng của các từ lặp lại quá nhiều lần trong một mô tả dài.)*

#### Bước 2: Đo độ tương đồng bằng Cosine Similarity
Độ tương đồng giữa vector hồ sơ/truy vấn người dùng $\vec{q}$ và vector sản phẩm $\vec{d}_i$ được tính bằng:

$$\text{sim}(\vec{q}, \vec{d}_i) = \cos(\vec{q}, \vec{d}_i) = \frac{\vec{q} \cdot \vec{d}_i}{\|\vec{q}\| \, \|\vec{d}_i\|}$$

Giá trị nằm trong $[0, 1]$ đối với vector không âm (như TF-IDF). Điểm càng gần $1$ thì sản phẩm càng khớp với truy vấn/hồ sơ người dùng.

#### Bước 3: Lọc ràng buộc cứng & Xếp hạng (Scoring)
Sau khi tính độ tương đồng ngữ nghĩa/nội dung, hệ thống kết hợp các bộ lọc cứng (ví dụ: `price_max`, `category`, `exclude_features`) và điểm cộng mềm (ví dụ: ưu tiên danh mục/rating) để xếp hạng và chọn ra *Top-K* ứng viên kèm lý do tương ứng (từ khóa chung, thương hiệu, thuộc tính khớp).

*(Trong phiên bản v2 sử dụng `chromadb` và `langchain-chroma`, ý tưởng cốt lõi của Content-Based không đổi — ta có thể nâng cấp hoặc kết hợp TF-IDF với **dense semantic embeddings** để tìm kiếm theo ngữ nghĩa tốt hơn ngay cả khi người dùng dùng từ đồng nghĩa.)*

#### Điểm mạnh và điểm yếu của RS thuần Content-Based
- **Điểm mạnh:** Tính toán xác định (deterministic), nhanh, minh bạch, giải thích được lý do (*"vì khớp danh mục, thương hiệu, từ khóa"*), không bịa thông tin.
- **Điểm yếu:** Không tự hiểu câu hỏi hội thoại tự nhiên nhiều điều kiện phủ định (*"không mùi, không cồn"*), không xử lý được tham chiếu ngữ cảnh (*"cái thứ 2 có rẻ hơn không?"*), khó cập nhật sở thích linh hoạt qua đối thoại, và lời giải thích ghép mẫu còn cứng nhắc.

---

## 7. Kết hợp RS + Agent thành hệ thống MAS-RS hoàn chỉnh

### 7.1. Vì sao kết hợp RS + LLM Agent?

Sự kết hợp giữa **RS truyền thống** và **LLM Multi-Agent** mang tính bổ trợ trực tiếp — bên này bù đúng điểm yếu của bên kia:

| Khía cạnh | RS truyền thống (Content-Based) | LLM Agent (`Model + Harness`) | Hệ thống MAS-RS kết hợp |
|---|---|---|---|
| Hiểu ngôn ngữ tự nhiên & hội thoại | Yếu (cần input sạch/form) | Rất mạnh | Hiểu tốt tiếng Việt/Anh, cả phủ định & tham chiếu lượt trước |
| Lọc số học & xếp hạng trên catalog | Rất mạnh, nhanh, lặp lại được | Kém nếu để tự nhớ/tự xếp | Xác định, chính xác, không bịa sản phẩm |
| Giải thích & tương tác | Mẫu câu cứng | Tự nhiên, cá nhân hóa theo ngữ cảnh | Vừa mượt mà vừa **grounded 100%** vào bằng chứng từ RS |
| Thích nghi theo phản hồi | Cần cập nhật thủ công/batch | Bắt được tín hiệu khen/chê tức thì | `Interpreter` tách feedback → `Feedback Agent` cập nhật User KB ngay |

### 7.2. Luồng vận hành end-to-end trong MAS-RS

Xét ví dụ thực tế (cũng chính là kịch bản chạy trong `experiments/demo_interpreter_responder.py`):

> **User:** *"Tìm cho mình kem dưỡng ẩm cho da dầu không mùi dưới 25 USD"*

```mermaid
sequenceDiagram
    participant U as User
    participant I as Interpreter Agent
    participant M as Manager (Orchestrator)
    participant RS as User Agent / Item Agent (Content-Based RS)
    participant R as Responder Agent

    U->>I: "Tìm cho mình kem dưỡng ẩm cho da dầu không mùi dưới 25 USD"
    I->>I: Model phân tích + Harness sanitize & validate
    I->>M: InterpretedRequest (intent="recommend", language="vi", search_query="fragrance-free moisturizer for oily skin", price_max=25, exclude=["fragrance"])
    M->>RS: Truy vấn theo User Profile + Item KB (vector/TF-IDF + lọc cứng)
    RS-->>M: Top-K RecommendedItem (B001SKIN01, B002SKIN02 + price, rating, reason, evidence)
    M->>R: ResponderInput (user_query, language="vi", recommended_items, reflection_notes...)
    R->>R: Model diễn đạt + Harness _verify_grounding()
    R-->>U: Câu trả lời tiếng Việt tự nhiên + thẻ sản phẩm hợp lệ + câu hỏi gợi ý tiếp
```

Qua ví dụ trên, ta thấy rõ **2 agent đã xây dựng chính là hai cây cầu nối RS vào thế giới hội thoại**:
1. **`Interpreter` (Cầu vào: Ngôn ngữ tự nhiên → Đầu vào RS):**
   - Dịch ý định người dùng thành cấu trúc `InterpretedRequest` chuẩn cho `Manager` và `Item Agent` (ví dụ chuyển nhu cầu tiếng Việt sang `search_query` tiếng Anh `"fragrance-free moisturizer for oily skin"`, tách `price_max = 25.0`, `include_features = ["moisturizer", "oily skin"]`, `exclude_features = ["fragrance"]`, đồng thời gợi ý `routing_hints = ["user_agent", "item_agent"]`).
   - Khi người dùng phàn nàn (*"cái này mùi nồng quá"*), `Interpreter` tự chuyển sang `intent = "feedback"` và điền `feedback_signal` để `Manager` đưa thẳng cho `Feedback Agent` cập nhật User Knowledge Base thay vì tìm kiếm sai mục đích.
2. **`Responder` (Cầu ra: Kết quả định lượng của RS → Trải nghiệm tư vấn):**
   - Nhận các `RecommendedItem` có điểm số và bằng chứng thực từ tầng RS (`Item Agent` / `Ranking`), diễn đạt lại bằng tiếng Việt tự nhiên kèm lý do vì sao từng món phù hợp.
   - Nhờ lớp `_verify_grounding()`, `Responder` đảm bảo các sản phẩm hiển thị và nhắc đến đều nằm trong danh sách kết quả thật từ RS, giữ nguyên tính trung thực vốn là điểm mạnh của hệ thống gợi ý truyền thống.

### 7.3. Khả năng mở rộng và tích hợp với phần còn lại của nhóm

Nhờ tài liệu giao ước [interpreter_responder_contract.md](interpreter_responder_contract.md) và hai adapter `make_interpreter_node` / `make_responder_node`, phần việc đã build có thể cắm thẳng vào đồ thị LangGraph (`StateGraph`) của bạn làm `Manager`:

```python
from langgraph.graph import END, START, StateGraph

from agents.interpreter import ALL_BEAUTY_DOMAIN, InterpreterAgent, make_interpreter_node
from agents.responder import ResponderAgent, make_responder_node

interpreter = InterpreterAgent.from_env(default_domain=ALL_BEAUTY_DOMAIN)
responder = ResponderAgent.from_env()

graph = StateGraph(dict)
graph.add_node("interpreter", make_interpreter_node(interpreter))
graph.add_node("manager", manager_node)
graph.add_node("responder", make_responder_node(responder))

graph.add_edge(START, "interpreter")
graph.add_edge("interpreter", "manager")
graph.add_edge("manager", "responder")
graph.add_edge("responder", END)

app = graph.compile()
```

Ngoài ra, nhờ thiết kế **`DomainContext`** và trường **`attributes: dict[str, Any]`** mở rộng trên `RecommendedItem`, toàn bộ cặp `Interpreter` – `Responder` **không bị khóa cứng vào một ngành hàng duy nhất**: chỉ cần đổi `DomainContext` (mặc định có sẵn ví dụ `ALL_BEAUTY_DOMAIN`) là có thể chuyển sang điện tử, sách, thời trang hay bất kỳ catalog nào khác.

---

## 8. Tổng kết & Kết quả kiểm thử hiện tại

### 8.1. Tóm tắt các thành phần đã hoàn thiện (nhánh `Hieu_v2`)

| Nhóm file | Nội dung chính |
|---|---|
| `agents/interpreter/` | `InterpreterAgent` đầy đủ (`schemas.py`, `llm.py`, `prompts.py`, `agent.py`, `node.py`, `__init__.py`) |
| `agents/responder/` | `ResponderAgent` đầy đủ (`schemas.py`, `llm.py`, `prompts.py`, `agent.py`, `node.py`, `__init__.py`) |
| `.env.example` | Mẫu biến môi trường kết nối Gemini OpenAI-compatible API (`gemini-3.8-flash`) |
| `docs/interpreter_responder_contract.md` | Tài liệu contract & hướng dẫn ghép vào LangGraph `Manager` cho cả nhóm |
| `experiments/demo_interpreter_responder.py` | Script CLI chạy thử pipeline `Interpreter → Mock Manager → Responder` (`--mock` / `--live`) |
| `tests/test_interpreter.py`, `tests/test_responder.py` | 15 unit test dùng Fake LLM kiểm chứng mọi nhánh logic, guardrails, grounding và fallback |

### 8.2. Kết quả kiểm chứng

- **Unit test (`pytest`):** Đã chạy `pytest tests/test_interpreter.py tests/test_responder.py` (Python 3.14.8, pytest 8.4.2) với kết quả: **`15 passed in 3.20s`**.
  - `tests/test_interpreter.py`: 8/8 passed.
  - `tests/test_responder.py`: 7/7 passed.
- **Kiểm tra tích hợp mô phỏng (`--mock`):** `experiments/demo_interpreter_responder.py --mock` chạy hoàn tất (`exit code 0`), sinh đúng `interpreted_request`, câu trả lời tiếng Việt mạch lạc, `referenced_item_ids: ["B001SKIN01", "B002SKIN02"]` và `grounding_verified: true`.

### 8.3. Hướng phát triển tiếp theo
1. Đánh giá thực nghiệm trên bộ câu hỏi kiểm thử thật với API Gemini (`--live`): đo độ chính xác phân loại `intent`, tỷ lệ trích xuất đúng `filters`, tỷ lệ `grounding_verified` và độ trễ phản hồi.
2. Thống nhất lần cuối tên key trong `State` chung với thành viên phụ trách `Manager`, `User Agent`, `Item Agent`, `Feedback Agent` và `Reflector`.
3. Nối trực tiếp tầng **RS Content-Based** (TF-IDF và/hoặc ChromaDB embedding retrieval) vào `Item Agent` để hoàn thiện luồng MAS-RS đầu–cuối có dữ liệu thật.
