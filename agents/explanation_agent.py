from __future__ import annotations

from .catalog_agent import Candidate
from .data import Product


class ExplanationAgent:
    def explain(
        self,
        candidate: Candidate,
        seed: Product | None,
        profile=None,
    ) -> str:
        """Tạo lý do gợi ý ngắn gọn, có dấu, xác định.

        `profile` là `UserProfile | None` (optional để tương thích ngược với
        các caller cũ chỉ truyền 2 đối số). Khi có profile sẽ xét thêm
        `preferred_category` để giải thích điểm cộng ranking.
        """
        reasons: list[str] = []
        preferred_category = getattr(profile, "preferred_category", None)

        if seed is not None and seed.category == candidate.product.category:
            reasons.append(f"Cùng danh mục {candidate.product.category}")

        if (
            preferred_category
            and candidate.product.category == preferred_category
            and (
                seed is None
                or seed.category != preferred_category
                or f"Cùng danh mục {candidate.product.category}" not in reasons
                or True  # vẫn ghi nhận khớp ưu tiên dù trùng danh mục seed
            )
        ):
            label = f"Khớp danh mục bạn ưu tiên ({preferred_category})"
            if label not in reasons and (
                seed is None or seed.category != candidate.product.category
            ):
                reasons.append(label)
            elif seed is not None and seed.category == candidate.product.category:
                # Gộp ý để không lặp: "Cùng danh mục X (đúng ưu tiên của bạn)"
                reasons[0] = f"Cùng danh mục {candidate.product.category} (đúng ưu tiên của bạn)"

        if seed is not None:
            if seed.brand == candidate.product.brand:
                reasons.append(f"Cùng thương hiệu {candidate.product.brand}")

            shared_tags = sorted(set(seed.tags).intersection(candidate.product.tags))
            if shared_tags:
                readable = ", ".join(tag.replace("-", " ") for tag in shared_tags[:3])
                reasons.append(f"Chung chủ đề: {readable}")

        if reasons:
            text = "; ".join(reasons)
            return text[0].upper() + text[1:] + "."

        return self._fallback(candidate, seed is not None)

    def _fallback(self, candidate: Candidate, has_seed: bool) -> str:
        similarity = candidate.similarity
        subject = (
            "lựa chọn của bạn" if has_seed else "mô tả sở thích của bạn"
        )
        if similarity >= 0.5:
            level = "rất gần"
        elif similarity >= 0.2:
            level = "liên quan"
        elif similarity > 0:
            level = "mở rộng từ"
        else:
            return (
                "Gợi ý khám phá ngoài hồ sơ hiện tại "
                f"(cosine similarity {similarity:.2f})."
            )
        return (
            f"Nội dung {level} với {subject} "
            f"(cosine similarity {similarity:.2f})."
        )
