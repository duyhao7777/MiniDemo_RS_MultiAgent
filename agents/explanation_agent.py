from __future__ import annotations

from .catalog_agent import Candidate
from .data import Product


class ExplanationAgent:
    def explain(self, candidate: Candidate, seed: Product | None) -> str:
        reasons = []
        if seed and seed.category == candidate.product.category:
            reasons.append(f"cung danh muc {candidate.product.category}")

        if seed:
            shared_tags = sorted(set(seed.tags).intersection(candidate.product.tags))
            if shared_tags:
                readable_tags = ", ".join(tag.replace("-", " ") for tag in shared_tags[:3])
                reasons.append(f"co chu de chung: {readable_tags}")

        if reasons:
            return "; ".join(reasons).capitalize() + "."
        return (
            "Noi dung gan voi lua chon cua ban "
            f"(cosine similarity {candidate.similarity:.2f})."
        )
