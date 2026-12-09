from __future__ import annotations

import re

from .catalog_agent import Candidate
from .data import Product
from .profile_agent import UserProfile
from .text_processing import normalize_vietnamese


class ExplanationAgent:
    def explain(
        self,
        candidate: Candidate,
        seed: Product | None,
        profile: UserProfile | None = None,
        query_text: str = "",
    ) -> str:
        """Tạo lý do tiếng Việt, giữ tương thích với caller truyền hai đối số."""
        reasons: list[str] = []
        preferred_category = profile.preferred_category if profile else None

        if seed is not None and seed.category == candidate.product.category:
            if preferred_category == candidate.product.category:
                reasons.append(
                    f"Cùng danh mục {candidate.product.category}, đúng danh mục bạn ưu tiên"
                )
            else:
                reasons.append(f"Cùng danh mục {candidate.product.category}")

        if (
            preferred_category == candidate.product.category
            and (seed is None or seed.category != candidate.product.category)
        ):
            reasons.append(f"Khớp danh mục ưu tiên {preferred_category}")

        if seed is not None:
            if seed.brand == candidate.product.brand:
                reasons.append(f"Cùng thương hiệu {candidate.product.brand}")

            shared_tags = sorted(set(seed.tags).intersection(candidate.product.tags))
            if shared_tags:
                readable_tags = ", ".join(
                    tag.replace("-", " ") for tag in shared_tags[:3]
                )
                reasons.append(f"Chung chủ đề: {readable_tags}")

        if query_text.strip():
            product_tokens = set(
                normalize_vietnamese(candidate.product.searchable_text).split()
            )
            matched_terms: list[str] = []
            seen_terms: set[str] = set()
            for term in re.findall(r"[^\W_]+", query_text, flags=re.UNICODE):
                normalized_term = normalize_vietnamese(term)
                folded_term = term.casefold()
                if (
                    normalized_term
                    and normalized_term in product_tokens
                    and folded_term not in seen_terms
                ):
                    matched_terms.append(term)
                    seen_terms.add(folded_term)
            if matched_terms:
                reasons.append(f"Khớp từ khóa: {', '.join(matched_terms[:6])}")

        if reasons:
            text = "; ".join(reasons)
            return text[0].upper() + text[1:] + "."

        return self._fallback(candidate, seed is not None)

    def _fallback(self, candidate: Candidate, has_seed: bool) -> str:
        similarity = candidate.similarity
        subject = "sản phẩm bạn chọn" if has_seed else "mô tả sở thích của bạn"

        if similarity >= 0.5:
            level = "rất gần"
        elif similarity >= 0.2:
            level = "có liên quan"
        elif similarity > 0:
            level = "có một số điểm tương đồng"
        else:
            return "Gợi ý khám phá thêm ngoài các nội dung khớp trực tiếp."

        return (
            f"Nội dung {level} với {subject} "
            f"(độ tương đồng TF-IDF {similarity:.2f})."
        )
