# Báo cáo Kỹ thuật: Domain-Specific Agent (Model + Harness + Pluggable Core)

> **Agent:** `domain_specific_agent` · **Thư mục:** `agents/Domain-Specific Agent/`
> **Kiến trúc:** **Agent = Model + Harness** + **Generic Domain Core** + **Pluggable Domain Config** + **Strategy Pattern**.
> **Domain minh họa (PoC):** `all_beauty` (chưa phải domain cố định của nhóm; có thể thay bằng domain mới mà không sửa core).

---

## 1. Cơ sở khoa học & Vai trò theo bài báo gốc

Theo **Portugal, Alencar & Cowan (IEEE Big Data 2024)** (*An Agentic AI-based Multi-Agent Framework for Recommender Systems*, Section III, Table II & Figure 1):
* **Trách nhiệm bài báo định nghĩa:** *Domain-Specific Agent* là tác nhân chuyên biệt giúp **tinh chỉnh gợi ý** (*recommendation refiner*) dựa trên tri thức lĩnh vực và **biến đổi đầu ra** (*recommendation transformation*) sang cấu trúc đặc thù của miền (ví dụ gom nhóm, so sánh thuộc tính, lịch trình...). Agent chỉ giao tiếp với **Manager**, không thay thế *Interpreter*, *Item Agent*, *User Agent*, *Reflector* hay *Responder*.
* **Tham khảo liên quan:** Kiến trúc cộng tác phân vai từ *MACRec* (Wang et al., 2024), *MAS4POI* (2024), *Rec4Agentverse* (2024) và nguyên tắc kiểm tra bằng chứng thuộc tính sản phẩm từ *Shopping Queries / ESCI* (Reddy et al., 2022).
* **Đề xuất kỹ thuật của module này:**
  1. Tách hoàn toàn **Generic Core** khỏi nghiệp vụ Beauty để dễ đổi domain sau này.
  2. Bọc toàn bộ pipeline bằng **Model + Harness**: `Config`, `Guardrails`, `TerminationPolicy`, `Memory`, `Context`, `Sandbox`, `Tracer` JSONL, `Completion Verifier` bằng code và `Finalizer`.
  3. **Bounded 2-Call Hybrid Workflow**: tối đa 2 lần gọi LLM (`Planning` + `Synthesis`), mọi bước kiểm tra bằng chứng, lọc ràng buộc cứng và tính điểm chạy hoàn toàn deterministic bằng Python.

---

## 2. Phân vai: Harness — LLM — Deterministic Core

| Thành phần | Vai trò | Không làm gì |
|---|---|---|
| **Harness** (`harness/loop.py`) | Điều phối vòng B1–B5, dựng context, kiểm tra `Guardrails` & `TerminationPolicy`, chạy tool, ghi trace `.runs/*.jsonl`, gọi verifier bằng code và đóng gói `FinalAnswer` | Không tự thay đổi quyết định chuyên ngành |
| **Model / LLM** (`model/client.py`, Gemini hoặc `MockLLM`) | **Call #1 (Planning):** hiểu truy vấn tự nhiên, nhận diện tiêu chí, polarity, priority và mode. **Call #2 (Synthesis):** chọn item cuối từ tập ứng viên đã qua lọc cứng | Không tự tính điểm, không bịa `item_id`/`rule_id`, không khôi phục item bị loại |
| **Deterministic Tools & Core** (`knowledge.py`, `evidence.py`, `constraints.py`, `scoring.py`, `strategies/`) | Trích bằng chứng có truy vết, lọc cứng Hard Constraints & Exclusions, tính điểm cấu hình được, biến đổi kết quả và ghi artifact vào `workspace/refined/` | Không gọi LLM |
| **Validator & Verifier** (`validation.py`, `tasks/domain_refine.py`) | Kiểm tra semantic grounding (`query_quote` ↔ `rule_id`), chặn hallucination/prompt injection và xác minh file JSON ghi trong sandbox | Không tin kết quả tự nhận từ LLM |

---

## 3. Công thức Scoring cấu hình được (`scoring.json`)

Điểm của mỗi ứng viên vượt qua Hard Constraints được tính trong `scoring.py`:

$$\text{final\_score} = \text{clip}_{[0, 1]}\Big(\text{base\_score} + w_{\text{adj}} \cdot \text{domain\_signal}\Big)$$

* Bảo toàn `base_score` gốc từ đầu vào (không ghi đè).
* Chỉ tính trên các tiêu chí áp dụng được (`applicable`); không cộng điểm cho `unknown`, không phạt `not_applicable`.
* Nếu không có tiêu chí domain nào khớp, giữ nguyên thứ tự ranking ban đầu.
* Mỗi item trả về `score_breakdown` đầy đủ (`base_score`, `product_type_relevance`, `attribute_match_score`, `preference_score`, `conflict_penalty`, `domain_score`, `final_score`).

---

## 4. Các chế độ biến đổi đầu ra (Domain Transformation)

1. **`shortlist`**: Danh sách sản phẩm tinh chỉnh kèm `evidence`, `score_breakdown` và `selection_reason`.
2. **`category_groups`**: Phân nhóm sản phẩm theo `category` chính xác của từng item (mỗi ID xuất hiện đúng 1 lần).
3. **`product_comparison`**: Bảng so sánh cấu trúc theo các thuộc tính được hỏi (rõ `matching`, `conflicting`, `unknown` — không tự bịa thuộc tính thiếu).

---

## 5. Hướng dẫn chạy & Kiểm thử

```powershell
cd "d:\MiniDemo_RS_MultiAgent\agents\Domain-Specific Agent"

# Chạy qua Harness (MockLLM offline + in trace)
..\..\.venv\Scripts\python.exe main.py --query "must be fragrance-free moisturizer for dry skin" --top-k 3 --echo-trace

# Chạy Rule-based trong Harness (0 LLM calls)
..\..\.venv\Scripts\python.exe main.py --rule-based --query "group waterproof products by category" --top-k 4

# Chạy với Gemini thật (cần GEMINI_API_KEY & GEMINI_MODEL trong .env)
..\..\.venv\Scripts\python.exe main.py --live --query "waterproof mascara" --top-k 3 --echo-trace

# Chạy toàn bộ 55 unit tests (offline)
..\..\.venv\Scripts\python.exe -m pytest -v

# Chạy đánh giá thực nghiệm & Ablation Study
..\..\.venv\Scripts\python.exe eval_ablation.py --top-k 3
```

---

## 6. Tóm tắt kết quả kiểm chứng hiện tại

* **Unit Tests:** **55/55 passed** (`pytest` và `unittest`), bao gồm 8 test `Model + Harness` (`test_harness.py`), 6 test độc lập domain trên fixture trung tính `test_domain` (`test_domain_independence.py`) và 10 regression tests (`test_v2_capabilities.py`).
* **Ablation Study (22 queries, K=3):** Rule-based Domain Agent đạt `P@3 = 0.8611` (so với baseline `0.5370`), `NDCG@3 = 1.0000`, `Product Type Accuracy = 100%`, `No-match Accuracy = 100%`, giảm `Constraint Violation Rate` từ `60%` xuống `10%`.
* **Live Gemini:** Code đã sẵn sàng (`main.py --live`, `eval_ablation.py --live`), chưa chạy đánh giá hàng loạt trên API thật để tránh tiêu tốn quota trong quá trình phát triển.

Xem chi tiết thêm tại:
* [ARCHITECTURE.md](ARCHITECTURE.md)
* [DOMAIN_GUIDE.md](DOMAIN_GUIDE.md)
* [EVALUATION.md](EVALUATION.md)
* [INTEGRATION.md](INTEGRATION.md)
