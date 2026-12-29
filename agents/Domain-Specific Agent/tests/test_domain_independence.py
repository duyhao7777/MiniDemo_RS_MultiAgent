"""Domain Independence Tests using a neutral test_domain fixture.

Proves that Generic Core works on a completely neutral domain (attribute_a,
attribute_b, category_x, category_y) without any Beauty config or core edits.
"""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from domain_specific_agent import (
    DefaultDomainStrategy,
    DomainSpecificAgent,
    GeminiDomainAgent,
    StructuredConstraint,
)
from domain_specific_agent.strategies.base import TransformationOutput


def _create_neutral_domain(root: Path, max_adj: float = 0.20) -> Path:
    d = root / "test_domain"
    d.mkdir(parents=True, exist_ok=True)
    (d / "domain.json").write_text(
        json.dumps(
            {
                "domain_id": "test_domain",
                "display_name": "Neutral Test Domain",
                "version": "1.0",
                "strategy": "default",
                "supported_modes": ["shortlist", "category_groups", "product_comparison"],
                "default_comparison_attributes": ["attribute_a", "attribute_b"],
                "safety_policy": "Neutral test domain policy.",
            }
        ),
        encoding="utf-8",
    )
    (d / "taxonomy.json").write_text(
        json.dumps(
            {
                "domain_id": "test_domain",
                "version": "1.0",
                "categories": {
                    "category_x": ["cat x", "category x"],
                    "category_y": ["cat y", "category y"],
                },
                "product_types": [
                    {"id": "type_alpha", "category": "category_x", "aliases": ["type alpha", "alpha"]},
                    {"id": "type_beta", "category": "category_y", "aliases": ["type beta", "beta"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    (d / "rules.json").write_text(
        json.dumps(
            {
                "domain_id": "test_domain",
                "version": "1.0",
                "max_adjustment": max_adj,
                "rules": [
                    {
                        "id": "attribute_a",
                        "label": "attribute A",
                        "query_aliases": ["attribute a", "has alpha feature"],
                        "positive_evidence": ["attribute a", "alpha feature"],
                        "negative_evidence": ["not attribute a", "lacks attribute a"],
                        "applicable_categories": ["category_x"],
                        "default_weight": 2.0,
                    },
                    {
                        "id": "attribute_b",
                        "label": "attribute B",
                        "query_aliases": ["attribute b", "beta feature"],
                        "positive_evidence": ["attribute b", "beta feature"],
                        "negative_evidence": ["not attribute b", "no beta feature"],
                        "applicable_categories": ["category_x", "category_y"],
                        "default_weight": 1.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (d / "scoring.json").write_text(
        json.dumps(
            {
                "domain_id": "test_domain",
                "version": "1.0",
                "max_adjustment": max_adj,
                "product_type_bonus": 0.0,
                "product_type_mismatch_penalty": 0.25,
                "conflict_penalty_weight": max_adj,
            }
        ),
        encoding="utf-8",
    )
    return d


class _CaptureLLM:
    def __init__(self, responses: list[dict]):
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.payloads: list[dict] = []

    def generate_json(self, system: str, payload: dict, schema: dict) -> dict:
        self.prompts.append(system)
        self.payloads.append(payload)
        return self.responses.pop(0)


class _CustomInjectedStrategy(DefaultDomainStrategy):
    def transform(self, plan, ranked_items, items_by_id, top_k):
        base = super().transform(plan, ranked_items, items_by_id, top_k)
        trans = dict(base.transformation)
        trans["custom_strategy_marker"] = "injected_ok"
        return TransformationOutput(
            items=base.items,
            groups=base.groups,
            comparison=base.comparison,
            transformation=trans,
        )


class TestDomainIndependence(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.domain_dir = _create_neutral_domain(Path(self.tmp.name))
        self.items = [
            {
                "item_id": "T1",
                "title": "Alpha Item One",
                "description": "Includes attribute a and attribute b.",
                "category": "category_x",
                "product_type": "type_alpha",
                "attributes": {"metric_val": 10},
                "score": 0.50,
            },
            {
                "item_id": "T2",
                "title": "Alpha Item Two",
                "description": "Lacks attribute a, has beta feature.",
                "category": "category_x",
                "product_type": "type_alpha",
                "attributes": {"metric_val": 50},
                "score": 0.65,
            },
            {
                "item_id": "T3",
                "title": "Beta Item Three",
                "description": "Has attribute b only.",
                "category": "category_y",
                "product_type": "type_beta",
                "attributes": {"metric_val": 20},
                "score": 0.60,
            },
        ]

    def test_load_neutral_domain_without_beauty(self):
        agent = DomainSpecificAgent(domain=self.domain_dir)
        self.assertEqual(agent.domain, "test_domain")
        self.assertEqual({r.id for r in agent.rules}, {"attribute_a", "attribute_b"})
        self.assertIsInstance(agent.strategy, DefaultDomainStrategy)

    def test_rule_detection_constraints_evidence_and_scoring_on_neutral_domain(self):
        agent = DomainSpecificAgent(domain=self.domain_dir)
        res = agent.refine_full(
            self.items,
            "must be attribute a for type alpha",
            top_k=3,
            structured_constraints=[
                StructuredConstraint(field="metric_val", operator="less_than", value=30)
            ],
        )
        self.assertEqual(res.domain, "test_domain")
        self.assertEqual(res.active_rules, ("attribute_a",))
        self.assertEqual([x.item_id for x in res.items], ["T1"])
        # max_adjustment=0.20 in neutral domain scoring.json -> 0.50 + 0.20 = 0.70
        self.assertAlmostEqual(res.items[0].adjusted_score, 0.70)
        self.assertEqual(res.items[0].evidence[0].status, "catalog_claim")

    def test_default_transformations_on_neutral_domain(self):
        agent = DomainSpecificAgent(domain=self.domain_dir)
        grouped = agent.refine_full(self.items, "group by category attribute b", top_k=3)
        self.assertEqual(grouped.mode, "category_groups")
        self.assertEqual({g["category"] for g in grouped.groups}, {"category_x", "category_y"})

        compared = agent.refine_full(self.items, "compare attribute a and attribute b", top_k=2)
        self.assertEqual(compared.mode, "product_comparison")
        self.assertIsNotNone(compared.comparison)
        self.assertEqual(compared.comparison["requested_attributes"], ["attribute_a", "attribute_b"])

    def test_no_knowledge_leakage_between_instances(self):
        neutral = DomainSpecificAgent(domain=self.domain_dir)
        beauty = DomainSpecificAgent(domain="all_beauty")
        self.assertNotEqual(neutral.domain, beauty.domain)
        self.assertNotIn("waterproof", {r.id for r in neutral.rules})
        self.assertNotIn("attribute_a", {r.id for r in beauty.rules})

    def test_custom_strategy_injection_without_core_modification(self):
        agent_base = DomainSpecificAgent(domain=self.domain_dir)
        custom = _CustomInjectedStrategy(agent_base.knowledge)
        agent = DomainSpecificAgent(domain=self.domain_dir, strategy=custom)
        res = agent.refine_full(self.items, "attribute b", top_k=2)
        self.assertEqual(res.transformation.get("custom_strategy_marker"), "injected_ok")

    def test_llm_prompts_generated_dynamically_for_neutral_domain(self):
        llm = _CaptureLLM(
            [
                {
                    "mode": "shortlist",
                    "criteria": [
                        {
                            "rule_id": "attribute_a",
                            "polarity": "positive",
                            "priority": "required",
                            "query_quote": "attribute a",
                        }
                    ],
                },
                {"selected_ids": ["T1"], "groups": []},
            ]
        )
        agent = GeminiDomainAgent(llm, domain=self.domain_dir)
        res = agent.refine(self.items, "must have attribute a", top_k=2)
        self.assertEqual(res.domain, "test_domain")
        self.assertEqual([x.item_id for x in res.items], ["T1"])
        # Verify prompts mention Neutral Test Domain and contain NO hardcoded Beauty text
        self.assertIn("Neutral Test Domain", llm.prompts[0])
        self.assertIn("test_domain", llm.prompts[0])
        self.assertNotIn("all_beauty", llm.prompts[0].casefold())
        self.assertNotIn("skincare", llm.prompts[0].casefold())


if __name__ == "__main__":
    unittest.main()
