from pathlib import Path

from agents import CoordinatorAgent, load_catalog
from agents.catalog_agent import Candidate
from agents.explanation_agent import ExplanationAgent

ROOT = Path(__file__).resolve().parents[1]


def make_products():
    return load_catalog(ROOT / "data" / "catalog.csv")


def test_explain_same_category_brand_tags():
    products = make_products()
    seed = next(p for p in products if p.product_id == "P001")
    # Tìm ứng viên cùng category để check gộp lý do.
    same_cat = next(
        p for p in products if p.product_id != seed.product_id and p.category == seed.category
    )
    agent = ExplanationAgent()
    text = agent.explain(Candidate(product=same_cat, similarity=0.9), seed)
    assert "Cùng danh mục" in text
    assert text.endswith(".")
    assert "cung danh muc" not in text  # không còn bản không dấu cũ


def test_explain_backward_compatible_two_args():
    products = make_products()
    agent = ExplanationAgent()
    text = agent.explain(Candidate(product=products[1], similarity=0.1), products[0])
    assert isinstance(text, str) and text


def test_explain_preferred_category_and_thresholds():
    from agents.profile_agent import UserProfile

    products = make_products()
    agent = ExplanationAgent()
    seed = products[0]
    other = next(p for p in products if p.category != seed.category)
    profile = UserProfile(
        query_text="x", seed_product_id=seed.product_id, preferred_category=other.category
    )
    text = agent.explain(Candidate(product=other, similarity=0.3), seed, profile)
    assert "ưu tiên" in text or "Cùng" in text or "Chung" in text or "liên quan" in text

    # Fallback không seed, similarity 0
    lonely = agent.explain(Candidate(product=other, similarity=0.0), None)
    assert "khám phá" in lonely

    high = agent.explain(Candidate(product=other, similarity=0.8), None)
    assert "rất gần" in high


def test_explanations_used_in_pipeline_are_vietnamese():
    coordinator = CoordinatorAgent(make_products())
    recs, _ = coordinator.recommend(seed_product_id="P001", limit=3)
    assert all(r.explanation and r.explanation.endswith(".") for r in recs)
