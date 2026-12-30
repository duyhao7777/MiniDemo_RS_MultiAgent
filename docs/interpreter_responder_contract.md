# Contract đề xuất: Interpreter & Responder Agent

Tài liệu này mô tả giao ước (input/output & LangGraph state) của 2 agent **`interpreter`** và **`responder`** theo kiến trúc multi-agent (`User → Interpreter → Manager → Responder → User`), dùng để gửi nhóm (đặc biệt là bạn làm `Manager`) review và thống nhất.

---

## 1. Cấu hình môi trường (`.env`)

Copy từ `.env.example` thành `.env` (file `.env` đã nằm trong `.gitignore`, không commit key):

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
GEMINI_MODEL=gemini-3.8-flash
INTERPRETER_TEMPERATURE=0.0
RESPONDER_TEMPERATURE=0.4
LLM_TIMEOUT_SECONDS=30
LLM_MAX_RETRIES=2
```

---

## 2. Cấu trúc code

```text
agents/
├── interpreter/
│   ├── schemas.py    # InterpreterInput, InterpretedRequest, DomainContext, QueryFilters, FeedbackSignal
│   ├── prompts.py    # System prompt song ngữ Việt/Anh, hỗ trợ domain linh hoạt + few-shot
│   ├── llm.py        # Factory kết nối Gemini qua OpenAI-compatible endpoint
│   ├── agent.py      # InterpreterAgent (structured output -> JSON fallback -> hard fallback + guardrails)
│   └── node.py       # make_interpreter_node() cho LangGraph
└── responder/
    ├── schemas.py    # ResponderInput, RecommendedItem, ResponderOutput, DraftedResponse
    ├── prompts.py    # System prompt chống hallucination + format theo từng mode
    ├── llm.py        # Factory kết nối Gemini qua OpenAI-compatible endpoint
    ├── agent.py      # ResponderAgent (deterministic fast-path + grounding check + fallback)
    └── node.py       # make_responder_node() cho LangGraph
```

---

## 3. State đề xuất dùng chung với `Manager` (LangGraph)

Hai node hiện nhận/trả `dict` để dễ cắm vào bất kỳ `TypedDict` hoặc Pydantic state nào của `Manager`.

### Đầu vào `interpreter_node` đọc từ `state`
| Key | Bắt buộc | Mô tả |
|---|---|---|
| `user_message` | Có (hoặc `messages`) | Câu chat gốc của user |
| `user_id` | Không | Mã user để theo dõi phiên |
| `session_id` | Không | Mã phiên hội thoại |
| `chat_history` | Không (hoặc `messages`) | Lịch sử hội thoại gần đây (`[{"role": "user"|"assistant", "content": "..."}]`) |
| `last_recommended_items` | Không | Danh sách item vừa hiển thị lượt trước (để giải tham chiếu *"cái thứ 2"*, *"nó"*) |
| `domain_context` | Không | Metadata domain (`DomainContext` hoặc dict). Mặc định linh hoạt, có sẵn preset `ALL_BEAUTY_DOMAIN` |

### Đầu ra `interpreter_node` ghi vào `state`
| Key | Mô tả |
|---|---|
| `interpreted_request` | `InterpretedRequest` (dict): `raw_query`, `intent`, `language` (`vi`/`en`), `search_query` (theo ngôn ngữ catalog), `rewritten_query` (theo ngôn ngữ user), `filters`, `feedback_signal`, `references`, `needs_clarification`, `clarifying_questions`, `routing_hints`, `confidence`, `used_fallback` |

Các giá trị `intent`: `recommend`, `compare`, `ask_detail`, `feedback`, `clarify`, `chitchat`, `out_of_scope`.

Các gợi ý `routing_hints` khớp với kiến trúc: `user_agent`, `item_agent`, `domain_agent`, `searcher`, `tools`, `feedback_agent`, `goal_planner`.

### Đầu vào `responder_node` đọc từ `state`
| Key | Bắt buộc | Mô tả |
|---|---|---|
| `interpreted_request` | Khuyến nghị | Output từ `interpreter_node` |
| `user_message` | Không | Fallback nếu chưa có `interpreted_request.raw_query` |
| `recommended_items` | Không | List `RecommendedItem` hoặc dict (`item_id`/`id`, `title`/`name`, `price`, `currency`, `category`, `brand`, `rating`, `review_count`, `score`, `reason`, `evidence`, `url`, `image_url`, `attributes`) |
| `clarifying_questions` | Không | Câu hỏi làm rõ (từ Interpreter hoặc Manager) |
| `feedback_summary` | Không | Tóm tắt phản hồi đã được `Feedback Agent` ghi nhận |
| `reflection_notes` | Không | Nhận xét từ `Reflector` (nếu có) |
| `domain_notes` | Không | Ghi chú chuyên môn từ `Domain-Specific Agent` |
| `search_summary` | Không | Tóm tắt từ `Searcher` |
| `tool_outputs` | Không | Kết quả từ `Tools` (`list[str]`) |
| `user_profile_summary` | Không | Tóm tắt sở thích từ `User Agent` |
| `error_message` | Không | Thông báo lỗi nội bộ (Responder sẽ tự chuyển sang câu xin lỗi thân thiện, không lộ stack trace) |

### Đầu ra `responder_node` ghi vào `state`
| Key | Mô tả |
|---|---|
| `response` | `ResponderOutput` (dict): `message`, `mode`, `language`, `referenced_item_ids`, `display_items`, `suggested_followups`, `grounding_verified`, `ungrounded_item_ids`, `used_fallback` |
| `final_answer` | Chuỗi Markdown (`response["message"]`) tiện hiển thị trực tiếp lên UI |

---

## 4. Cách cắm vào `StateGraph` của `Manager`

```python
from langgraph.graph import END, START, StateGraph

from agents.interpreter import ALL_BEAUTY_DOMAIN, InterpreterAgent, make_interpreter_node
from agents.responder import ResponderAgent, make_responder_node

interpreter = InterpreterAgent.from_env(default_domain=ALL_BEAUTY_DOMAIN)
responder = ResponderAgent.from_env()

graph = StateGraph(dict)  # hoặc GraphState TypedDict của Manager
graph.add_node("interpreter", make_interpreter_node(interpreter))
graph.add_node("manager", manager_node)
graph.add_node("responder", make_responder_node(responder))

graph.add_edge(START, "interpreter")
graph.add_edge("interpreter", "manager")
graph.add_edge("manager", "responder")
graph.add_edge("responder", END)

app = graph.compile()
```

---

## 5. Điểm cần lưu ý khi chạy test / demo

1. Cài dependencies mới của nhánh v2:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Chạy unit test (không cần API key, dùng mock LLM):
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/test_interpreter.py tests/test_responder.py
   ```
3. Chạy thử demo pipeline giả lập Manager:
   ```powershell
   # Không cần API key
   .\.venv\Scripts\python.exe experiments/demo_interpreter_responder.py --mock

   # Chạy với Gemini thật (sau khi cấu hình .env)
   .\.venv\Scripts\python.exe experiments/demo_interpreter_responder.py --live --query "Tìm kem dưỡng ẩm cho da dầu không mùi dưới 25 USD"
   ```
