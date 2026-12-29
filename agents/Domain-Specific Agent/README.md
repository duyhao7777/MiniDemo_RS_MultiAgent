# Domain-Specific Agent (Model + Harness + Pluggable Domain Core)

> **Agent:** `domain_specific_agent` · **Thư mục:** `agents/Domain-Specific Agent/`
> **Kiến trúc:** **Agent = Model + Harness** kết hợp **Generic Domain Core + Pluggable Domain Config + Strategy Pattern**.
> **Domain minh họa (PoC):** `all_beauty` (có thể thay bằng domain chính của nhóm mà không sửa core).

---

## 1. Cấu trúc thư mục

```text
agents/Domain-Specific Agent/
├── main.py                        # CLI chính duy nhất
├── eval_ablation.py               # Đánh giá thực nghiệm & Ablation Study (22 queries)
├── pyproject.toml                 # Cấu hình pytest + pyrefly
├── .env.example                   # Mẫu GEMINI_API_KEY / GEMINI_MODEL
├── .gitignore                     # Bỏ qua .env, workspace/, .runs/
├── requirements.txt               # Thuần Python stdlib (0 dependency bắt buộc)
├── README.md                      # Tài liệu nhanh ở gốc
│
├── domain_specific_agent/
│   ├── __init__.py                # Public exports
│   ├── config.py                  # Config (domain, model, budget, sandbox, runs_dir)
│   ├── settings.py                # Đọc .env an toàn không cần package ngoài
│   ├── schemas.py                 # CandidateItem, DomainPlan, DomainResult, AgentResult, ...
│   ├── baseline.py                # Helper load_sample_items() & tfidf_baseline_rank()
│   ├── agent.py                   # DomainSpecificAgent (deterministic core engine)
│   ├── llm_agent.py               # GeminiDomainAgent (direct refine + run_with_harness)
│   ├── gemini_client.py           # Stdlib Gemini REST client
│   │
│   ├── model/                     # LLM interface, GeminiClient & offline MockLLM
│   ├── prompts/                   # Prompt XML-tagged sinh động từ DomainConfig
│   ├── tools/                     # Sandbox + 3 deterministic domain tools
│   ├── guardrails/                # Allowlist + fail-closed human approval
│   ├── memory/                    # Short-term memory & observation clipping
│   ├── context/                   # Context builder (system prompt + memory)
│   ├── termination/               # Stop policy (steps, tool calls, LLM budget, loop, stuck)
│   ├── completion/                # Code-based completion check & reflection feedback
│   ├── finalizer/                 # Structured FinalAnswer builder
│   ├── observability/             # Tracer JSONL (.runs/<run_id>.jsonl)
│   ├── harness/                   # AgentHarness bounded loop (B1-B5)
│   ├── tasks/                     # Objective artifact verifier & reader
│   │
│   ├── knowledge.py               # Dynamic DomainKnowledge loader & taxonomy
│   ├── evidence.py                # Deterministic lexical + structured evidence engine
│   ├── constraints.py             # Hard / Soft / Exclusion + 9-operator constraint engine
│   ├── scoring.py                 # Configurable weighted scoring engine
│   ├── validation.py              # Semantic grounding & hallucination control
│   ├── strategies/                # Strategy Pattern (base, default, beauty)
│   └── domains/                   # Pluggable domain configs (all_beauty/)
│
├── data/                          # Dataset mẫu (36 items), benchmark (22 queries) & ground truth
├── docs/                          # Báo cáo & tài liệu chi tiết
├── tests/                         # 55 unit tests (Core, Harness, Regressions, Domain Independence)
├── workspace/                     # Runtime sandbox artifacts (gitignore)
└── .runs/                         # JSONL trace logs (gitignore)
```

---

## 2. Chạy nhanh (PowerShell)

```powershell
cd "d:\MiniDemo_RS_MultiAgent\agents\Domain-Specific Agent"

# 1. Chạy qua Harness (MockLLM offline + ghi trace .runs/ + verify artifact workspace/refined/)
..\..\.venv\Scripts\python.exe main.py --query "must be fragrance-free moisturizer for dry skin" --top-k 3 --echo-trace

# 2. Chạy chế độ Rule-based trong Harness (0 LLM call)
..\..\.venv\Scripts\python.exe main.py --rule-based --query "group waterproof products by category" --top-k 4

# 3. Chạy chế độ Product Comparison (xuất JSON đầy đủ)
..\..\.venv\Scripts\python.exe main.py --query "compare these moisturizers based on fragrance and hydration" --top-k 3 --json

# 4. Chạy với Gemini thật (cần GEMINI_API_KEY và GEMINI_MODEL trong .env)
..\..\.venv\Scripts\python.exe main.py --live --query "waterproof mascara" --top-k 3 --echo-trace

# 5. Chạy toàn bộ 55 unit tests (offline, không cần API key)
..\..\.venv\Scripts\python.exe -m pytest -v

# 6. Chạy đánh giá thực nghiệm & Ablation Study
..\..\.venv\Scripts\python.exe eval_ablation.py --top-k 3
```

---

## 3. Tài liệu chi tiết (`docs/`)

- [docs/README.md](docs/README.md) — Báo cáo tổng quan: khái niệm, cơ sở khoa học, Model + Harness, công thức điểm và kết quả.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Sơ đồ kiến trúc Mermaid, Sequence Diagram, Class Diagram, Strategy Pattern.
- [docs/DOMAIN_GUIDE.md](docs/DOMAIN_GUIDE.md) — Hướng dẫn 10 bước thay `all_beauty` bằng domain chính của nhóm.
- [docs/EVALUATION.md](docs/EVALUATION.md) — Thiết kế thực nghiệm, benchmark 22 queries, kết quả Ablation & Domain Independence.
- [docs/INTEGRATION.md](docs/INTEGRATION.md) — Hợp đồng API và hướng tích hợp tương lai vào Multi-Agent System.
