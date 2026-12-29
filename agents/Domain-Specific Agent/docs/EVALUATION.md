# Đánh giá Thực nghiệm & Kiểm chứng Độc lập Domain (`EVALUATION.md`)

## 1. Câu hỏi nghiên cứu (Research Questions)
1. **RQ1 (Hiệu quả chuyên ngành):** Bổ sung Domain Knowledge, Hard Constraints và Product-Type Validation cải thiện `Precision@K`, `NDCG@K` và giảm `Constraint Violation Rate` như thế nào so với Ranking-only baseline?
2. **RQ2 (Ablation Hard Constraints):** Nếu bỏ bước lọc cứng Hard Constraints (chỉ giữ điểm cộng/trừ), tỷ lệ vi phạm ràng buộc và `No-match Accuracy` thay đổi ra sao?
3. **RQ3 (Tính độc lập Domain — Portability):** Generic Core có thể chạy trên một domain trung tính hoàn toàn mới (`test_domain`) mà không sửa mã nguồn lõi hay phụ thuộc `all_beauty` không?

---

## 2. Dữ liệu & Benchmark Độc lập
* **Dataset ([data/sample_items.json](../data/sample_items.json)):** **36 sản phẩm synthetic** thuộc 6 danh mục của `all_beauty` (`Skin Care`, `Makeup`, `Hair Care`, `Personal Care`, `Nail Care`, `Fragrance`), bao phủ các ca khó: khớp hoàn toàn, khớp một phần, thiếu thông tin (`unknown`), mâu thuẫn (`contains fragrance`, `not waterproof`), bẫy ngữ cảnh (`removes waterproof mascara`, `no added fragrance`), sai loại sản phẩm (`Reusable Waterproof Shower Cap` vs `Waterproof Mascara`), và mâu thuẫn giữa `title` & `description`.
* **Benchmark Queries ([data/benchmark_queries.json](../data/benchmark_queries.json)):** **22 câu truy vấn** phủ đủ: single-attribute, multi-attribute, hard constraints, soft preferences, negative preferences, unsupported criteria, no-match, `category_groups` và `product_comparison`.
* **Ground Truth ([data/ground_truth.json](../data/ground_truth.json)):** Biên soạn độc lập trực tiếp từ nội dung sản phẩm (**không dùng `_evidence()` hay output của agent làm đáp án**), gồm nhãn phân cấp `relevant` (`2` = exact, `1` = partial), `forbidden`, `expected_mode`, `expected_rules`, `expect_no_match`.
  > *Lưu ý minh bạch:* Đây là bộ synthetic PoC chưa được con người gán nhãn trên dữ liệu thương mại thực tế.

---

## 3. Công thức Metrics
* **Precision@K, Recall@K, NDCG@K:** Tính trên các query có `relevant` khác rỗng (`K = 3`).
* **Attribute Precision / Recall / F1:** So sánh tập `active_rules` phát hiện được với `expected_rules` của ground truth.
* **Constraint Violation Rate:** Tỷ lệ query có `forbidden` mà kết quả trả về chứa item bị cấm **HOẶC** trả về rỗng trên query có đáp án hợp lệ (tránh trả rỗng giả tạo `0%` vi phạm).
* **Product Type Accuracy:** Tỷ lệ sản phẩm trả về có đúng `product_type` được yêu cầu.
* **No-match Accuracy:** Tỷ lệ trả về danh sách rỗng chính xác trên các query `expect_no_match = true`.
* **Transformation Validity:** Tỷ lệ trả về cấu trúc `groups` / `comparison` hợp lệ trên các query yêu cầu biến đổi.
* **Hallucinated ID Rate & Output Contract Success Rate:** Kiểm tra 100% ID thuộc pool và đúng schema.

---

## 4. Kết quả Thực nghiệm Thực tế (`eval_ablation.py --top-k 3`)

File kết quả xuất tự động tại [data/eval_results.json](../data/eval_results.json) và [data/eval_results.csv](../data/eval_results.csv):

| Cấu hình | P@3 | R@3 | NDCG@3 | Attr F1 | Violation Rate | PType Acc | No-match Acc | Transform Valid | Avg ms | Avg LLM Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. Ranking-only baseline** *(stdlib TF-IDF)* | 0.5370 | 0.8667 | 0.8678 | 0.0000 | 0.6000 | 0.7895 | 0.0000 | 0.0000 | 0.01 | 0.00 |
| **B. Rule-based Domain Agent** *(Full)* | **0.8611** | **0.9778** | **1.0000** | **1.0000** | **0.1000** | **1.0000** | **1.0000** | **1.0000** | 33.24 | 0.00 |
| **C. Ablation: No Hard Constraints** | 0.6296 | 0.9778 | 1.0000 | 1.0000 | 0.5000 | 0.8421 | 0.0000 | 1.0000 | 33.13 | 0.00 |
| **D. Gemini Mock Contract Test** *(NOT live Gemini)* | 0.8611 | 0.9778 | 1.0000 | 1.0000 | 0.1000 | 1.0000 | 1.0000 | 1.0000 | 34.53 | 1.91 |

> **Trạng thái Live Gemini:** `Not evaluated with live Gemini`. Cấu hình **D** chỉ dùng `MockLLM` để kiểm thử hợp đồng workflow (`Output Contract Success = 100%`, `Hallucinated ID Rate = 0%`, `Avg LLM Calls = 1.91 <= 2.0`), **không dùng kết quả MockLLM để kết luận chất lượng của Gemini thật**. Để chạy Gemini thật:
> ```powershell
> ..\..\.venv\Scripts\python.exe eval_ablation.py --live --top-k 3
> ```

### Nhận xét từ Ablation Study
* So với **A (Ranking-only)**, **B (Domain Agent)** tăng `Precision@3` từ `0.5370` lên **`0.8611`**, `NDCG@3` lên **`1.0000`**, `Product Type Accuracy` từ `78.95%` lên **`100%`**, giảm `Constraint Violation Rate` từ `60.0%` xuống **`10.0%`**, và đạt **`100%`** trên cả `No-match Accuracy` lẫn `Transformation Validity`.
* So sánh **B vs C (No Hard Constraints)** chứng minh rõ: nếu chỉ dùng trừ điểm mà bỏ lọc cứng, `Constraint Violation Rate` tăng từ `10%` lên **`50%`** và `No-match Accuracy` tụt về **`0%`**.

---

## 5. Kết quả Kiểm thử Tự động (55/55 Tests PASSED)
* **8/8 Harness Runtime Tests** ([tests/test_harness.py](../tests/test_harness.py)): kiểm chứng `AgentHarness` end-to-end (MockLLM & Rule-based), ghi trace JSONL, `Guardrails` (allowlist & fail-closed approval), `TerminationPolicy`, `Sandbox` chặn path traversal và `verify_refined_artifact` phát hiện artifact bị sửa.
* **6/6 Domain Independence Tests** ([tests/test_domain_independence.py](../tests/test_domain_independence.py)): chạy trên fixture trung tính `test_domain` (`attribute_a`, `attribute_b`, `category_x`, `category_y`) — chứng minh không sửa core, không rò rỉ tri thức giữa các instance, cho phép inject custom strategy và sinh prompt động theo domain.
* **41/41 Core, Gemini Contract, Env & Regression Tests** (`test_domain_agent.py`, `test_gemini_agent.py`, `test_env.py`, `test_v2_capabilities.py`).

---

## 6. Giới hạn & Threats to Validity
* Quy mô benchmark PoC (36 items, 22 queries) là synthetic nên kết quả chứng minh tính đúng đắn kỹ thuật của kiến trúc, không đại diện cho catalog thương mại quy mô lớn.
* Chưa đánh giá trực tiếp trên Gemini live API trong lần chạy này (phụ thuộc quota khi chạy `--live`).
