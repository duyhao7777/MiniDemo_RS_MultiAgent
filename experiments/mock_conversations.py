"""Dữ liệu catalog mẫu và các kịch bản hội thoại nhiều lượt (tiếng Việt) cho MAS-RS."""

from __future__ import annotations

from typing import Any

# Danh mục sản phẩm mẫu bằng tiếng Việt (mô phỏng nhóm làm đẹp & chăm sóc cá nhân)
MOCK_CATALOG: list[dict[str, Any]] = [
    {
        "item_id": "B001SKIN01",
        "title": "Kem dưỡng ẩm dạng gel không mùi CalmGlow",
        "brand": "CalmGlow",
        "category": "Chăm sóc da",
        "price": 18.5,
        "currency": "USD",
        "rating": 4.6,
        "review_count": 324,
        "score": 0.94,
        "reason": "Kết cấu gel không dầu, không mùi, phù hợp da dầu và dưới 20 USD.",
        "evidence": ["không mùi", "da dầu", "dạng gel", "dưỡng ẩm"],
        "attributes": {
            "loai_da": "da dầu",
            "khong_mui": True,
            "thuan_chay": True,
            "dung_tich": "50ml",
            "spf": None,
        },
    },
    {
        "item_id": "B002SKIN02",
        "title": "Sữa dưỡng phục hồi hàng rào da Niacinamide PureDew",
        "brand": "PureDew",
        "category": "Chăm sóc da",
        "price": 22.0,
        "currency": "USD",
        "rating": 4.4,
        "review_count": 187,
        "score": 0.89,
        "reason": "Kết cấu nhẹ chứa niacinamide hỗ trợ phục hồi da, có hương thảo mộc dịu nhẹ.",
        "evidence": ["niacinamide", "kết cấu nhẹ", "phục hồi da"],
        "attributes": {
            "loai_da": "da dầu / hỗn hợp",
            "khong_mui": False,
            "mui_huong": "thảo mộc nhẹ",
            "dung_tich": "75ml",
            "spf": None,
        },
    },
    {
        "item_id": "B003SKIN03",
        "title": "Kem gel cấp ẩm dịu nhẹ AquaSoft",
        "brand": "AquaSoft",
        "category": "Chăm sóc da",
        "price": 14.9,
        "currency": "USD",
        "rating": 4.5,
        "review_count": 512,
        "score": 0.91,
        "reason": "Giá mềm, không mùi, dạng gel phù hợp cho da dầu và da nhạy cảm.",
        "evidence": ["không mùi", "giá mềm", "dạng gel", "da nhạy cảm"],
        "attributes": {
            "loai_da": "da dầu / nhạy cảm",
            "khong_mui": True,
            "thuan_chay": False,
            "dung_tich": "50ml",
            "spf": None,
        },
    },
    {
        "item_id": "B004SKIN04",
        "title": "Sữa rửa mặt yến mạch dịu nhẹ DermaCalm",
        "brand": "DermaCalm",
        "category": "Chăm sóc da",
        "price": 13.0,
        "currency": "USD",
        "rating": 4.7,
        "review_count": 410,
        "score": 0.92,
        "reason": "Không xà phòng, không mùi, chứa chiết xuất yến mạch dành cho da nhạy cảm.",
        "evidence": ["dịu nhẹ", "da nhạy cảm", "không mùi", "sữa rửa mặt"],
        "attributes": {
            "loai_da": "da nhạy cảm",
            "khong_mui": True,
            "thuan_chay": True,
            "dung_tich": "200ml",
        },
    },
    {
        "item_id": "B005HAIR01",
        "title": "Dầu gội Argan không sulfate SilkRoot",
        "brand": "SilkRoot",
        "category": "Chăm sóc tóc",
        "price": 16.5,
        "currency": "USD",
        "rating": 4.5,
        "review_count": 265,
        "score": 0.90,
        "reason": "Làm sạch dịu nhẹ không chứa sulfate, hỗ trợ giảm khô xơ cho tóc khô.",
        "evidence": ["không sulfate", "tóc khô", "dầu argan"],
        "attributes": {
            "loai_toc": "tóc khô",
            "khong_sulfate": True,
            "dung_tich": "300ml",
        },
    },
    {
        "item_id": "B006HAIR02",
        "title": "Dầu gội khóa ẩm thực vật BotaniCare",
        "brand": "BotaniCare",
        "category": "Chăm sóc tóc",
        "price": 19.0,
        "currency": "USD",
        "rating": 4.3,
        "review_count": 143,
        "score": 0.86,
        "reason": "Cấp ẩm sâu từ chiết xuất thực vật, an toàn cho tóc khô và tóc nhuộm.",
        "evidence": ["cấp ẩm", "tóc khô", "an toàn cho tóc nhuộm"],
        "attributes": {
            "loai_toc": "tóc khô / tóc nhuộm",
            "khong_sulfate": True,
            "dung_tich": "250ml",
        },
    },
    {
        "item_id": "B007MAKE01",
        "title": "Son dưỡng ẩm Hyaluronic thuần chay VelvetKiss",
        "brand": "VelvetKiss",
        "category": "Trang điểm",
        "price": 12.0,
        "currency": "USD",
        "rating": 4.6,
        "review_count": 298,
        "score": 0.91,
        "reason": "Son dưỡng thuần chay, cấp ẩm nhẹ nhàng, có chống nắng SPF 15.",
        "evidence": ["thuần chay", "son dưỡng", "dưỡng ẩm", "SPF 15"],
        "attributes": {
            "thuan_chay": True,
            "khong_mui": True,
            "spf": 15,
            "hieu_ung": "bóng nhẹ tự nhiên",
        },
    },
    {
        "item_id": "B008SKIN05",
        "title": "Serum cấp ẩm Vitamin B5 thuần chay GlowLab",
        "brand": "GlowLab",
        "category": "Chăm sóc da",
        "price": 26.0,
        "currency": "USD",
        "rating": 4.8,
        "review_count": 640,
        "score": 0.95,
        "reason": "Serum vitamin B5 thuần chay, không mùi, cấp ẩm sâu dưới 30 USD.",
        "evidence": ["thuần chay", "serum cấp ẩm", "vitamin B5", "không mùi"],
        "attributes": {
            "thuan_chay": True,
            "khong_mui": True,
            "dung_tich": "30ml",
            "spf": None,
        },
    },
    {
        "item_id": "B009FRAG01",
        "title": "Nước hoa cam chanh thanh mát CitrusMist EDT",
        "brand": "CitrusMist",
        "category": "Nước hoa",
        "price": 34.0,
        "currency": "USD",
        "rating": 4.4,
        "review_count": 175,
        "score": 0.88,
        "reason": "Hương cam chanh tươi mát, dễ dùng hằng ngày, dưới 40 USD.",
        "evidence": ["cam chanh", "hương nhẹ", "dùng hằng ngày"],
        "attributes": {
            "mui_huong": "cam chanh tươi mát",
            "dung_tich": "50ml",
            "nong_do": "EDT",
        },
    },
    {
        "item_id": "B010FRAG02",
        "title": "Xịt thơm toàn thân hương vani ấm AmberNote",
        "brand": "AmberNote",
        "category": "Nước hoa",
        "price": 29.5,
        "currency": "USD",
        "rating": 4.2,
        "review_count": 119,
        "score": 0.84,
        "reason": "Hương vani ngọt ấm, dung tích lớn 100ml với mức giá dễ tiếp cận.",
        "evidence": ["vani", "hương ấm", "giá mềm"],
        "attributes": {
            "mui_huong": "vani ngọt ấm",
            "dung_tich": "100ml",
            "nong_do": "Body Mist",
        },
    },
]


# Mỗi kịch bản chỉ chứa câu text thô người dùng gõ ở từng lượt.
# mock_interpreted / mock_response chỉ dùng cho chế độ --mock;
# ở chế độ --live, InterpreterAgent và ResponderAgent thật sẽ tự sinh.
MOCK_SCENARIOS: dict[str, dict[str, Any]] = {
    "multiturn_skincare": {
        "title": "Kịch bản 1: Hội thoại 4 lượt (Gợi ý → So sánh → Phản hồi → Tinh chỉnh)",
        "description": (
            "Minh họa cách Session State tự lưu chat_history & last_recommended_items "
            "để Interpreter giải tham chiếu ('cái thứ nhất', 'cái thứ hai', 'cái thứ 2')."
        ),
        "user_id": "user_vi_01",
        "turns": [
            {
                "user_message": "Tìm kem dưỡng ẩm cho da dầu dưới 25 USD, gợi ý 2 sản phẩm.",
                "mock_interpreted": {
                    "intent": "recommend",
                    "language": "vi",
                    "search_query": "kem dưỡng ẩm cho da dầu",
                    "rewritten_query": "Tìm 2 kem dưỡng ẩm cho da dầu dưới 25 USD.",
                    "filters": {
                        "category": "Chăm sóc da",
                        "price_max": 25.0,
                        "currency": "USD",
                        "include_features": ["dưỡng ẩm", "da dầu"],
                        "top_k": 2,
                    },
                    "routing_hints": ["user_agent", "item_agent"],
                    "confidence": 0.95,
                    "reasoning_summary": "Yêu cầu gợi ý kèm danh mục, loại da, ngân sách và số lượng.",
                },
                "manager_item_ids": ["B001SKIN01", "B002SKIN02"],
                "mock_response": {
                    "message": (
                        "Mình gợi ý 2 kem dưỡng ẩm phù hợp cho da dầu dưới 25 USD:\n\n"
                        "1. **Kem dưỡng ẩm dạng gel không mùi CalmGlow** (CalmGlow — 18.50 USD, 4.6/5, 50ml): kết cấu gel không dầu, không mùi.\n"
                        "2. **Sữa dưỡng phục hồi hàng rào da Niacinamide PureDew** (PureDew — 22 USD, 4.4/5, 75ml): kết cấu nhẹ, có niacinamide hỗ trợ phục hồi da."
                    ),
                    "referenced_item_ids": ["B001SKIN01", "B002SKIN02"],
                    "suggested_followups": [
                        "So sánh cái thứ nhất với cái thứ hai giúp mình",
                        "Tìm thêm lựa chọn dưới 20 USD",
                    ],
                },
            },
            {
                "user_message": "So sánh cái thứ nhất với cái thứ hai giúp mình về giá và dung tích.",
                "mock_interpreted": {
                    "intent": "compare",
                    "language": "vi",
                    "search_query": "CalmGlow so với PureDew",
                    "rewritten_query": "So sánh B001SKIN01 và B002SKIN02 về giá và dung tích.",
                    "references": {
                        "is_followup": True,
                        "resolved_item_ids": ["B001SKIN01", "B002SKIN02"],
                        "resolved_item_names": [
                            "Kem dưỡng ẩm dạng gel không mùi CalmGlow",
                            "Sữa dưỡng phục hồi hàng rào da Niacinamide PureDew",
                        ],
                    },
                    "routing_hints": ["item_agent", "tools"],
                    "confidence": 0.96,
                    "reasoning_summary": "Câu so sánh nối tiếp tham chiếu vị trí 1 và 2 từ danh sách gợi ý trước.",
                },
                "manager_item_ids": ["B001SKIN01", "B002SKIN02"],
                "manager_notes": {"tool_outputs": ["CalmGlow: ~0.37 USD/ml | PureDew: ~0.29 USD/ml"]},
                "mock_response": {
                    "message": (
                        "So sánh nhanh 2 sản phẩm:\n\n"
                        "| Tiêu chí | CalmGlow | PureDew |\n"
                        "|---|---|---|\n"
                        "| Giá | 18.50 USD | 22 USD |\n"
                        "| Dung tích | 50ml | 75ml |\n"
                        "| Đánh giá | 4.6/5 | 4.4/5 |\n"
                        "| Mùi hương | Không mùi | Thảo mộc nhẹ |\n\n"
                        "Nếu ưu tiên không mùi và điểm đánh giá cao hơn, chọn **CalmGlow**. Nếu muốn dung tích lớn với đơn giá/ml tiết kiệm hơn, **PureDew** lợi hơn (~0.29 USD/ml so với ~0.37 USD/ml)."
                    ),
                    "referenced_item_ids": ["B001SKIN01", "B002SKIN02"],
                    "suggested_followups": [
                        "Xem thêm loại không mùi rẻ hơn 20 USD",
                        "Mình không thích mùi thảo mộc",
                    ],
                },
            },
            {
                "user_message": "Cái thứ 2 mùi hơi nồng và giá hơi cao, mình thích dạng gel không mùi hơn.",
                "mock_interpreted": {
                    "intent": "feedback",
                    "language": "vi",
                    "search_query": "",
                    "rewritten_query": "Phản hồi không thích PureDew (B002SKIN02) vì mùi nồng và giá cao; thích dạng gel không mùi.",
                    "feedback_signal": {
                        "sentiment": "negative",
                        "target_item_ids": ["B002SKIN02"],
                        "target_item_names": ["Sữa dưỡng phục hồi hàng rào da Niacinamide PureDew"],
                        "liked_aspects": ["dạng gel", "không mùi"],
                        "disliked_aspects": ["mùi nồng", "giá cao"],
                        "reason": "Cái thứ 2 mùi hơi nồng và giá hơi cao.",
                        "action_hint": "avoid_similar",
                    },
                    "references": {
                        "is_followup": True,
                        "resolved_item_ids": ["B002SKIN02"],
                        "resolved_item_names": ["Sữa dưỡng phục hồi hàng rào da Niacinamide PureDew"],
                    },
                    "routing_hints": ["feedback_agent"],
                    "confidence": 0.94,
                    "reasoning_summary": "Phản hồi tiêu cực hướng vào sản phẩm số 2 kèm sở thích theo khía cạnh.",
                },
                "manager_item_ids": [],
                "manager_notes": {
                    "feedback_summary": "Đã ghi nhận tránh sản phẩm có hương liệu/giá cao như PureDew; ưu tiên kết cấu gel không mùi."
                },
                "mock_response": {
                    "message": (
                        "Cảm ơn bạn đã phản hồi! Mình đã ghi nhận:\n"
                        "- Tránh sản phẩm có mùi nồng hoặc giá cao như **Sữa dưỡng phục hồi hàng rào da Niacinamide PureDew**.\n"
                        "- Ưu tiên **kết cấu gel, không mùi**.\n\n"
                        "Bạn có muốn mình gợi ý lại các lựa chọn phù hợp hơn không?"
                    ),
                    "referenced_item_ids": [],
                    "suggested_followups": [
                        "Vậy gợi ý loại khác không mùi dưới 20 USD nhé",
                    ],
                },
            },
            {
                "user_message": "Vậy gợi ý loại khác không mùi dưới 20 USD nhé.",
                "mock_interpreted": {
                    "intent": "recommend",
                    "language": "vi",
                    "search_query": "kem dưỡng ẩm dạng gel không mùi cho da dầu",
                    "rewritten_query": "Gợi ý kem dưỡng ẩm dạng gel không mùi cho da dầu dưới 20 USD.",
                    "filters": {
                        "category": "Chăm sóc da",
                        "price_max": 20.0,
                        "currency": "USD",
                        "include_features": ["dạng gel", "dưỡng ẩm", "da dầu"],
                        "exclude_features": ["mùi hương"],
                        "top_k": 2,
                    },
                    "references": {
                        "is_followup": True,
                        "carried_constraints_summary": "Kế thừa ràng buộc: kem dưỡng cho da dầu, dạng gel, không mùi.",
                    },
                    "routing_hints": ["user_agent", "item_agent"],
                    "confidence": 0.95,
                    "reasoning_summary": "Lượt tinh chỉnh kế thừa loại da/kết cấu từ lịch sử và hạ trần giá xuống 20 USD.",
                },
                "manager_item_ids": ["B003SKIN03", "B001SKIN01"],
                "mock_response": {
                    "message": (
                        "Dựa trên sở thích mới của bạn (dạng gel, không mùi, dưới 20 USD), mình đề xuất:\n\n"
                        "1. **Kem gel cấp ẩm dịu nhẹ AquaSoft** (AquaSoft — 14.90 USD, 4.5/5): giá mềm nhất, không mùi, hợp da dầu/nhạy cảm.\n"
                        "2. **Kem dưỡng ẩm dạng gel không mùi CalmGlow** (CalmGlow — 18.50 USD, 4.6/5): thuần chay, không dầu, không mùi."
                    ),
                    "referenced_item_ids": ["B003SKIN03", "B001SKIN01"],
                    "suggested_followups": [
                        "Xem chi tiết hơn về AquaSoft",
                        "So sánh AquaSoft và CalmGlow",
                    ],
                },
            },
        ],
    },
    "ambiguous_then_refine": {
        "title": "Kịch bản 2: Câu hỏi mơ hồ → Hỏi lại làm rõ → Gợi ý dầu gội",
        "description": "Cho thấy fast-path zero-LLM của Responder ở mode clarification.",
        "user_id": "user_vi_02",
        "turns": [
            {
                "user_message": "Gợi ý cho tôi cái gì hay hay đi",
                "mock_interpreted": {
                    "intent": "clarify",
                    "language": "vi",
                    "search_query": "",
                    "rewritten_query": "Gợi ý sản phẩm nhưng chưa rõ loại và nhu cầu.",
                    "needs_clarification": True,
                    "clarifying_questions": [
                        "Bạn đang tìm loại sản phẩm nào (chăm sóc da, chăm sóc tóc, trang điểm hay nước hoa)?",
                        "Bạn có mức ngân sách hoặc yêu cầu đặc biệt nào không?",
                    ],
                    "routing_hints": ["user_agent"],
                    "confidence": 0.92,
                },
                "manager_item_ids": [],
                "mock_response": None,  # Responder tự xử lý bằng template (zero-LLM)
            },
            {
                "user_message": "Mình cần dầu gội dịu nhẹ cho tóc khô dưới 20 USD",
                "mock_interpreted": {
                    "intent": "recommend",
                    "language": "vi",
                    "search_query": "dầu gội dịu nhẹ cho tóc khô",
                    "rewritten_query": "Tìm dầu gội dịu nhẹ cho tóc khô dưới 20 USD.",
                    "filters": {
                        "category": "Chăm sóc tóc",
                        "price_max": 20.0,
                        "currency": "USD",
                        "include_features": ["dịu nhẹ", "tóc khô"],
                        "top_k": 2,
                    },
                    "routing_hints": ["user_agent", "item_agent"],
                    "confidence": 0.96,
                },
                "manager_item_ids": ["B005HAIR01", "B006HAIR02"],
                "mock_response": {
                    "message": (
                        "Mình tìm được 2 dầu gội dịu nhẹ cho tóc khô dưới 20 USD:\n\n"
                        "1. **Dầu gội Argan không sulfate SilkRoot** (SilkRoot — 16.50 USD, 4.5/5): không sulfate, hỗ trợ giảm khô xơ cho tóc khô.\n"
                        "2. **Dầu gội khóa ẩm thực vật BotaniCare** (BotaniCare — 19 USD, 4.3/5): cấp ẩm sâu, an toàn cho tóc nhuộm."
                    ),
                    "referenced_item_ids": ["B005HAIR01", "B006HAIR02"],
                    "suggested_followups": [
                        "So sánh 2 loại dầu gội này",
                        "Loại nào dung tích lớn hơn?",
                    ],
                },
            },
        ],
    },
    "vegan_and_detail": {
        "title": "Kịch bản 3: Sản phẩm thuần chay → Hỏi chi tiết thành phần (SPF / mùi)",
        "description": "Minh họa Responder trả lời trung thực khi dữ liệu sản phẩm thiếu thông tin SPF.",
        "user_id": "user_vi_03",
        "turns": [
            {
                "user_message": "Gợi ý son dưỡng hoặc serum cấp ẩm thuần chay dưới 30 USD.",
                "mock_interpreted": {
                    "intent": "recommend",
                    "language": "vi",
                    "search_query": "son dưỡng serum cấp ẩm thuần chay",
                    "rewritten_query": "Gợi ý son dưỡng hoặc serum cấp ẩm thuần chay dưới 30 USD.",
                    "filters": {
                        "price_max": 30.0,
                        "currency": "USD",
                        "include_features": ["thuần chay", "cấp ẩm"],
                        "top_k": 2,
                    },
                    "routing_hints": ["user_agent", "item_agent"],
                    "confidence": 0.96,
                },
                "manager_item_ids": ["B008SKIN05", "B007MAKE01"],
                "mock_response": {
                    "message": (
                        "Dưới đây là 2 sản phẩm thuần chay dưới 30 USD:\n\n"
                        "1. **Serum cấp ẩm Vitamin B5 thuần chay GlowLab** (GlowLab — 26 USD, 4.8/5, 30ml): không mùi, cấp ẩm sâu.\n"
                        "2. **Son dưỡng ẩm Hyaluronic thuần chay VelvetKiss** (VelvetKiss — 12 USD, 4.6/5): bóng nhẹ tự nhiên, có chống nắng SPF 15."
                    ),
                    "referenced_item_ids": ["B008SKIN05", "B007MAKE01"],
                    "suggested_followups": [
                        "Cái đầu tiên có SPF hay hương liệu không?",
                        "So sánh giá 2 sản phẩm này",
                    ],
                },
            },
            {
                "user_message": "Cái đầu tiên có SPF hay hương liệu không?",
                "mock_interpreted": {
                    "intent": "ask_detail",
                    "language": "vi",
                    "search_query": "Serum cấp ẩm Vitamin B5 thuần chay GlowLab SPF hương liệu",
                    "rewritten_query": "Kiểm tra GlowLab (B008SKIN05) có chứa SPF hoặc hương liệu không.",
                    "references": {
                        "is_followup": True,
                        "resolved_item_ids": ["B008SKIN05"],
                        "resolved_item_names": ["Serum cấp ẩm Vitamin B5 thuần chay GlowLab"],
                    },
                    "routing_hints": ["item_agent"],
                    "confidence": 0.97,
                },
                "manager_item_ids": ["B008SKIN05"],
                "mock_response": {
                    "message": (
                        "Thông tin về **Serum cấp ẩm Vitamin B5 thuần chay GlowLab**:\n"
                        "- **Hương liệu:** Sản phẩm **không mùi**.\n"
                        "- **SPF:** Hiện dữ liệu sản phẩm **chưa có thông tin SPF**."
                    ),
                    "referenced_item_ids": ["B008SKIN05"],
                    "suggested_followups": [
                        "Gợi ý sản phẩm cấp ẩm có SPF",
                        "So sánh với son dưỡng VelvetKiss",
                    ],
                },
            },
        ],
    },
    "no_results_and_chitchat": {
        "title": "Kịch bản 4: Chào hỏi → Không tìm thấy → Nới ngân sách",
        "description": "Minh họa mode chitchat và fast-path zero-LLM no_results trước khi nới điều kiện.",
        "user_id": "user_vi_04",
        "turns": [
            {
                "user_message": "Chào bạn, bạn giúp được gì cho mình?",
                "mock_interpreted": {
                    "intent": "chitchat",
                    "language": "vi",
                    "search_query": "",
                    "rewritten_query": "Chào hỏi và hỏi khả năng hỗ trợ.",
                    "routing_hints": [],
                    "confidence": 0.98,
                },
                "manager_item_ids": [],
                "mock_response": {
                    "message": "Chào bạn! Mình có thể gợi ý, so sánh và giải đáp thông tin sản phẩm làm đẹp theo đúng nhu cầu và ngân sách của bạn. Bạn đang muốn tìm món gì hôm nay?",
                    "referenced_item_ids": [],
                    "suggested_followups": [
                        "Tìm kem dưỡng ẩm cho da dầu",
                        "Gợi ý nước hoa dưới 40 USD",
                    ],
                },
            },
            {
                "user_message": "Tìm nước hoa dưới 5 USD.",
                "mock_interpreted": {
                    "intent": "recommend",
                    "language": "vi",
                    "search_query": "nước hoa",
                    "rewritten_query": "Tìm nước hoa dưới 5 USD.",
                    "filters": {
                        "category": "Nước hoa",
                        "price_max": 5.0,
                        "currency": "USD",
                        "top_k": 2,
                    },
                    "routing_hints": ["item_agent"],
                    "confidence": 0.95,
                },
                "manager_item_ids": [],
                "mock_response": None,  # Responder tự xử lý no_results
            },
            {
                "user_message": "Thôi dưới 40 USD cũng được.",
                "mock_interpreted": {
                    "intent": "recommend",
                    "language": "vi",
                    "search_query": "nước hoa",
                    "rewritten_query": "Tìm nước hoa dưới 40 USD.",
                    "filters": {
                        "category": "Nước hoa",
                        "price_max": 40.0,
                        "currency": "USD",
                        "top_k": 2,
                    },
                    "references": {
                        "is_followup": True,
                        "carried_constraints_summary": "Kế thừa danh mục Nước hoa; nới trần giá từ 5 USD lên 40 USD.",
                    },
                    "routing_hints": ["user_agent", "item_agent"],
                    "confidence": 0.96,
                },
                "manager_item_ids": ["B009FRAG01", "B010FRAG02"],
                "mock_response": {
                    "message": (
                        "Với ngân sách dưới 40 USD, mình có 2 gợi ý nước hoa sau:\n\n"
                        "1. **Nước hoa cam chanh thanh mát CitrusMist EDT** (CitrusMist — 34 USD, 4.4/5, 50ml): mùi cam chanh tươi mát, dễ dùng hằng ngày.\n"
                        "2. **Xịt thơm toàn thân hương vani ấm AmberNote** (AmberNote — 29.50 USD, 4.2/5, 100ml): mùi vani ngọt ấm, dung tích lớn giá mềm."
                    ),
                    "referenced_item_ids": ["B009FRAG01", "B010FRAG02"],
                    "suggested_followups": [
                        "So sánh CitrusMist và AmberNote",
                        "Mình thích mùi mát nhẹ hơn",
                    ],
                },
            },
        ],
    },
    "out_of_scope_and_unaccented_vi": {
        "title": "Kịch bản 5: Ngoài phạm vi → Tiếng Việt không dấu",
        "description": "Minh họa xử lý câu hỏi ngoài domain và câu tiếng Việt không dấu.",
        "user_id": "user_vi_05",
        "turns": [
            {
                "user_message": "Hôm nay thời tiết Sài Gòn có mưa không?",
                "mock_interpreted": {
                    "intent": "out_of_scope",
                    "language": "vi",
                    "search_query": "",
                    "rewritten_query": "Hỏi thời tiết Sài Gòn hôm nay.",
                    "routing_hints": [],
                    "confidence": 0.99,
                },
                "manager_item_ids": [],
                "mock_response": {
                    "message": "Mình chuyên tư vấn sản phẩm làm đẹp và chăm sóc cá nhân nên chưa hỗ trợ xem thời tiết được. Bạn cần mình gợi ý sản phẩm nào không?",
                    "referenced_item_ids": [],
                    "suggested_followups": [
                        "Gợi ý sữa rửa mặt dịu nhẹ",
                        "Gợi ý kem dưỡng ẩm không mùi",
                    ],
                },
            },
            {
                "user_message": "goi y sua rua mat diu nhe cho da nhay cam",
                "mock_interpreted": {
                    "intent": "recommend",
                    "language": "vi",
                    "search_query": "sữa rửa mặt dịu nhẹ cho da nhạy cảm",
                    "rewritten_query": "Gợi ý sữa rửa mặt dịu nhẹ cho da nhạy cảm.",
                    "filters": {
                        "category": "Chăm sóc da",
                        "include_features": ["dịu nhẹ", "da nhạy cảm"],
                        "top_k": 2,
                    },
                    "routing_hints": ["user_agent", "item_agent"],
                    "confidence": 0.93,
                },
                "manager_item_ids": ["B004SKIN04"],
                "mock_response": {
                    "message": (
                        "Mình gợi ý cho bạn:\n\n"
                        "1. **Sữa rửa mặt yến mạch dịu nhẹ DermaCalm** (DermaCalm — 13 USD, 4.7/5, 200ml): không xà phòng, không mùi, chứa yến mạch dịu nhẹ cho da nhạy cảm."
                    ),
                    "referenced_item_ids": ["B004SKIN04"],
                    "suggested_followups": [
                        "Gợi ý thêm kem dưỡng ẩm đi kèm cho da nhạy cảm",
                    ],
                },
            },
        ],
    },
}


def get_items_by_ids(item_ids: list[str]) -> list[dict[str, Any]]:
    """Tìm các sản phẩm theo đúng thứ tự danh sách ID truyền vào."""
    by_id = {item["item_id"]: item for item in MOCK_CATALOG}
    return [by_id[i] for i in item_ids if i in by_id]
