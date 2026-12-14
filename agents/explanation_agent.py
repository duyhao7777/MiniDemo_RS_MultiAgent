from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .catalog_agent import Candidate
from .data import Product
from .model_config import DEFAULT_CONFIG, RecommenderConfig
from .profile_agent import UserProfile
from .text_processing import normalize_vietnamese


def _stop_words_for(config: RecommenderConfig) -> frozenset[str]:
    """Return the same stop-word set the TF-IDF vectorizer uses."""
    # Config only allows None or "english"; sklearn resolves "english" to this set.
    if config.stop_words == "english":
        return frozenset(ENGLISH_STOP_WORDS)
    return frozenset()


class ExplanationAgent:
    def __init__(self, config: RecommenderConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self._stop_words = _stop_words_for(config)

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

    def explain_en(
        self,
        candidate: Candidate,
        seed: Product | None,
        profile: UserProfile | None = None,
        query_text: str = "",
    ) -> str:
        """English counterpart of explain(); uses the model's stop-word set."""
        # Reason order: category -> preferred category -> brand -> tags -> keywords.
        # TODO(Hieu): app.py still calls explain(); switch UI to explain_en().
        # TODO(Hao/Hoang): confirm whether seed/history matches may be cited.
        # TODO(Hao/Hieu): confirm reason order and wording.
        reasons: list[str] = []
        preferred_category = profile.preferred_category if profile else None

        if seed is not None and seed.category == candidate.product.category:
            if preferred_category == candidate.product.category:
                reasons.append(
                    f"Same category ({candidate.product.category}), "
                    "which matches your preferred category"
                )
            else:
                reasons.append(f"Same category ({candidate.product.category})")

        if (
            preferred_category == candidate.product.category
            and (seed is None or seed.category != candidate.product.category)
        ):
            reasons.append(f"Matches your preferred category ({preferred_category})")

        if seed is not None:
            if seed.brand == candidate.product.brand:
                reasons.append(f"Same brand ({candidate.product.brand})")

            shared_tags = sorted(set(seed.tags).intersection(candidate.product.tags))
            if shared_tags:
                readable_tags = ", ".join(
                    tag.replace("-", " ") for tag in shared_tags[:3]
                )
                reasons.append(f"Shared themes: {readable_tags}")

        if query_text.strip():
            # ASCII tokens only; skip stop words so no filtered term is cited.
            product_tokens = set(
                re.findall(r"[a-z0-9]+", candidate.product.searchable_text.lower())
            )
            matched_terms: list[str] = []
            seen_terms: set[str] = set()
            for term in re.findall(r"[a-z0-9]+", query_text.lower()):
                if (
                    term
                    and term in product_tokens
                    and term not in self._stop_words
                    and term not in seen_terms
                ):
                    matched_terms.append(term)
                    seen_terms.add(term)
            if matched_terms:
                reasons.append(f"Matched keywords: {', '.join(matched_terms[:6])}")

        if reasons:
            text = "; ".join(reasons)
            return text[0].upper() + text[1:] + "."

        return self._fallback_en(candidate, seed is not None)

    def _fallback_en(self, candidate: Candidate, has_seed: bool) -> str:
        similarity = candidate.similarity
        subject = "the selected product" if has_seed else "your described preferences"

        if similarity >= 0.5:
            level = "very close to"
        elif similarity >= 0.2:
            level = "related to"
        elif similarity > 0:
            level = "partially similar to"
        else:
            return "Suggested for discovery beyond direct matches."
        return (
            f"Content {level} {subject} "
            f"(TF-IDF similarity {similarity:.2f})."
        )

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
