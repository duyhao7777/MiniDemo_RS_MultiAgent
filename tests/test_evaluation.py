from pathlib import Path

import pytest

from agents import CoordinatorAgent, load_catalog
from agents.evaluation_agent import EvaluationAgent

ROOT = Path(__file__).resolve().parents[1]


def make_coordinator():
    return CoordinatorAgent(load_catalog(ROOT / "data" / "catalog.csv"))


def test_evaluate_empty_and_single():
    coordinator = make_coordinator()
    agent = coordinator.evaluation_agent
    assert agent.evaluate([], coordinator.catalog_agent).intra_list_diversity == 0.0

    recs, metrics = coordinator.recommend(seed_product_id="P001", limit=1)
    assert len(recs) == 1
    assert metrics.intra_list_diversity == 0.0
    assert 0 <= metrics.mean_relevance <= 1


def test_evaluate_with_similarity_matches_catalog():
    coordinator = make_coordinator()
    agent = EvaluationAgent()
    recs, _ = coordinator.recommend(seed_product_id="P001", limit=4)
    # Lấy ranked từ ranking để gọi evaluate trực tiếp.
    from agents.profile_agent import UserProfile

    profile = coordinator.profile_agent.build_profile(
        coordinator._products_by_id["P001"], "", None
    )
    candidates = coordinator.catalog_agent.retrieve(profile)
    ranked = coordinator.ranking_agent.rank(candidates, profile)[:4]

    via_catalog = agent.evaluate(ranked, coordinator.catalog_agent)
    via_fn = agent.evaluate_with_similarity(
        ranked,
        similarity_fn=coordinator.catalog_agent.similarity_between,
        total_count=len(coordinator.products),
    )
    assert via_catalog == via_fn


def test_evaluate_with_id_fn_and_invalid_total():
    coordinator = make_coordinator()
    profile = coordinator.profile_agent.build_profile(
        coordinator._products_by_id["P001"], "", None
    )
    ranked = coordinator.ranking_agent.rank(
        coordinator.catalog_agent.retrieve(profile), profile
    )[:3]
    by_id = {
        p.product_id: i
        for i, p in enumerate(coordinator.catalog_agent.products)
    }

    def id_fn(a, b):
        ia = by_id[a] if isinstance(a, str) else by_id[a.product_id]
        ib = by_id[b] if isinstance(b, str) else by_id[b.product_id]
        p = coordinator.catalog_agent.products[ia]
        q = coordinator.catalog_agent.products[ib]
        return coordinator.catalog_agent.similarity_between(p, q)

    out = EvaluationAgent().evaluate_with_similarity(
        ranked, similarity_fn=id_fn, total_count=len(coordinator.products)
    )
    assert 0 <= out.intra_list_diversity <= 1

    with pytest.raises(ValueError):
        EvaluationAgent().evaluate_with_similarity(ranked, id_fn, total_count=0)
