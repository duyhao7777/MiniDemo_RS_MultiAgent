from __future__ import annotations

import re

from .catalog_agent import Candidate
from .data import Product
from .text_processing import normalize_vietnamese


class ExplanationAgent:
    def explain(
        self,
        candidate: Candidate,
        seed: Product | None,
        query_text: str = "",
    ) -> str:
        reasons = []
        if seed and seed.category == candidate.product.category:
            reasons.append(f"cùng danh mục {candidate.product.category}")

        if seed:
            shared_tags = sorted(set(seed.tags).intersection(candidate.product.tags))
            if shared_tags:
                readable_tags = ", ".join(tag.replace("-", " ") for tag in shared_tags[:3])
                reasons.append(f"có chủ đề chung: {readable_tags}")

        if query_text.strip():
            product_tokens = set(normalize_vietnamese(candidate.product.searchable_text).split())
            matched_terms = []
            for term in re.findall(r"[^\W_]+", query_text, flags=re.UNICODE):
                normalized_term = normalize_vietnamese(term)
                if normalized_term and normalized_term in product_tokens and term not in matched_terms:
                    matched_terms.append(term)
            if matched_terms:
                reasons.append(f"khớp từ khóa: {', '.join(matched_terms[:6])}")

        if reasons:
            return "; ".join(reasons).capitalize() + "."
        return (
            "Nội dung có nét tương đồng với lựa chọn của bạn "
            f"(độ tương đồng TF-IDF {candidate.similarity:.2f})."
        )
