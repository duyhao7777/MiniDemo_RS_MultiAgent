# Kiến trúc Domain-Specific Agent (`ARCHITECTURE.md`)

Tài liệu mô tả kiến trúc **Model + Harness + Generic Domain Core + Strategy Pattern**, tách biệt tri thức domain khỏi lõi xử lý để có thể tái sử dụng khi nhóm chốt domain chính.

---

## 1. Kiến trúc tổng thể (Architecture Diagram)

```mermaid
flowchart TD
    IN["Input: Query + Candidate Items + Config"] --> CLI["main.py / GeminiDomainAgent"]
    CLI --> H["AgentHarness (harness/loop.py)"]

    subgraph HARNESS["Model + Harness Runtime"]
        H --> CTX["Context & Memory (context/, memory/)"]
        H --> GRD["Guardrails (guardrails/policy.py)"]
        H --> TRM["TerminationPolicy (termination/policy.py)"]
        H --> TRC["Tracer JSONL (observability/tracer.py -> .runs/)"]
        H --> VER["Completion Verifier (completion/, tasks/domain_refine.py)"]
        H --> FIN["Finalizer (finalizer/structured.py)"]
    end

    subgraph MODEL["Model Layer (model/, prompts/)"]
        LLM1["LLM Call #1: Planning (prompts/planner.py)"]
        LLM2["LLM Call #2: Synthesis (prompts/synthesis.py)"]
    end

    subgraph CORE["Generic Domain Core (100% Domain-Independent)"]
        KL["DomainKnowledge (knowledge.py)"]
        EV["DomainEvidenceEngine (evidence.py)"]
        CE["ConstraintEngine (constraints.py)"]
        SC["DomainScoringEngine (scoring.py)"]
        VL["Validator (validation.py)"]
        SB["Sandbox + Tools (tools/sandbox.py, domain_tools.py)"]
    end

    subgraph PLUG["Pluggable Domain Layer"]
        CFG["domains/<domain_id>/{domain,taxonomy,rules,scoring}.json"]
        STR["Strategy Registry (strategies/base, default, beauty)"]
    end

    CFG --> KL
    STR --> EV
    STR --> CE
    STR --> SC

    H --> LLM1 --> VL
    VL --> SB
    SB --> EV --> CE --> SC
    SC --> LLM2 --> VL
    VL --> SB --> VER --> FIN --> OUT["DomainAgentRunResult + workspace/refined/<hash>.json"]
```

---

## 2. Luồng thực thi Bounded B1–B5 (Sequence Diagram)

```mermaid
sequenceDiagram
    participant Caller as main.py / Manager
    participant Harness as AgentHarness
    participant Guard as Guardrails & Termination
    participant LLM as Gemini / MockLLM
    participant Tools as Deterministic Tools + Sandbox
    participant Verify as tasks/domain_refine.py

    Caller->>Harness: run_refinement(candidates, query, top_k)
    Harness->>Harness: B1: build_context(memory, system_prompt)
    Harness->>Guard: check("lookup_domain_knowledge")
    Guard-->>Harness: allowed
    Harness->>Tools: lookup_domain_knowledge()
    Tools-->>Harness: ToolObservation(ok=True)

    Harness->>Guard: register_llm_call() (1/2)
    Harness->>LLM: B2 Call #1 Planning (prompts/planner.py)
    LLM-->>Harness: JSON plan
    Harness->>Harness: validate_plan_response() (semantic grounding)

    Harness->>Guard: check("evaluate_and_score_candidates")
    Harness->>Tools: B3/B4 Evidence -> Hard Constraints -> Scoring
    Tools-->>Harness: eligible_ranked + rejections

    Harness->>Guard: register_llm_call() (2/2)
    Harness->>LLM: B2 Call #2 Synthesis (eligible pool only)
    LLM-->>Harness: JSON selected_ids + groups
    Harness->>Harness: validate_synthesis_response() + strategy.transform()

    Harness->>Guard: check("write_refined_result")
    Harness->>Tools: Sandbox.write_text("refined/<hash>.json")
    Harness->>Verify: B5 verify_refined_artifact() bằng code
    Verify-->>Harness: (True, detail)
    Harness-->>Caller: DomainAgentRunResult(run, result, output_path)
```

---

## 3. Phân tách Generic Core vs Domain-Specific

| Lớp | Thành phần | Tái sử dụng khi đổi domain? |
|---|---|---|
| **Model + Harness** | `config.py`, `harness/`, `guardrails/`, `termination/`, `memory/`, `context/`, `completion/`, `finalizer/`, `observability/`, `tools/`, `tasks/`, `model/`, `prompts/` | **100% tái sử dụng** |
| **Generic Core** | `schemas.py`, `knowledge.py`, `evidence.py`, `constraints.py`, `scoring.py`, `validation.py`, `agent.py`, `llm_agent.py`, `strategies/default.py` | **100% tái sử dụng** |
| **Domain Config** | `domains/all_beauty/{domain,taxonomy,rules,scoring}.json` | **Thay mới** bằng thư mục domain của nhóm |
| **Custom Strategy** | `strategies/beauty.py` | **Tùy chọn** — chỉ viết mới nếu domain có phép biến đổi/luật đặc thù ngoài `DefaultDomainStrategy` |

---

## 4. Quyết định thiết kế & Đánh đổi (Trade-offs)

1. **Thuần Python standard library:** Không phụ thuộc LangChain hay Pydantic ở runtime giúp chạy ngay trên Windows `.venv` (tránh lỗi DLL Application Control), dễ đọc và dễ bảo trì.
2. **Bounded 2-call LLM:** Khống chế cứng `max_llm_calls = 2` (và `0` call khi rỗng hoặc chạy `--rule-based`) thay vì vòng lặp ReAct tự do để kiểm soát độ trễ, chi phí và ngăn hallucination.
3. **Hard Constraints chạy trước Scoring và trước Synthesis:** Ứng viên vi phạm bị loại vĩnh viễn bằng code; Gemini không bao giờ nhìn thấy hay khôi phục được ứng viên bị loại.
4. **Path-based Sandbox:** `tools/sandbox.py` chặn `../` và symlink thoát ra ngoài `workspace/`. Đây là lớp bảo vệ đường dẫn cục bộ, không phải OS container.
