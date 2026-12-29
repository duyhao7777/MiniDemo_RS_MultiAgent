"""Unit tests for the Model + Harness runtime (matching agents/item/ harness guarantees)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from domain_specific_agent import (
    AgentHarness,
    Config,
    DomainSpecificAgent,
    GeminiDomainAgent,
    Guardrails,
    MockLLM,
    Sandbox,
    TerminationPolicy,
    TerminationReason,
)
from domain_specific_agent.tasks import read_refined_artifact, verify_refined_artifact


SAMPLE_CANDIDATES = [
    {
        "item_id": "M01",
        "title": "Waterproof Volume Mascara",
        "description": "Long-lasting waterproof mascara for bold lashes.",
        "category": "Makeup",
        "product_type": "mascara",
        "score": 0.80,
    },
    {
        "item_id": "M02",
        "title": "Waterproof Shower Cap",
        "description": "Reusable waterproof shower cap for bath.",
        "category": "Personal Care",
        "product_type": "shower_cap",
        "score": 0.95,
    },
    {
        "item_id": "M03",
        "title": "Everyday Classic Mascara",
        "description": "Easy to remove, not waterproof mascara.",
        "category": "Makeup",
        "product_type": "mascara",
        "score": 0.70,
    },
]


class TestHarnessRuntime(unittest.TestCase):
    def test_harness_end_to_end_mock_llm_writes_verified_artifact_and_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = Config(
                domain="all_beauty",
                workspace=root / "workspace",
                runs_dir=root / ".runs",
                echo_trace=False,
            )
            agent = GeminiDomainAgent(MockLLM("all_beauty"), config=cfg)
            run_res = agent.run_with_harness(
                SAMPLE_CANDIDATES, "must be waterproof mascara", top_k=2
            )

            self.assertTrue(run_res.completed)
            self.assertEqual(run_res.run.reason, TerminationReason.COMPLETED)
            self.assertEqual(run_res.run.llm_calls, 2)
            self.assertIsNotNone(run_res.result)
            assert run_res.result is not None
            self.assertEqual([i.item_id for i in run_res.result.items], ["M01"])

            # Verify JSONL trace exists and contains run_start + completion_check + run_end
            trace_path = Path(run_res.run.trace_path)
            self.assertTrue(trace_path.is_file())
            events = [json.loads(line)["event"] for line in trace_path.read_text(encoding="utf-8").splitlines()]
            self.assertIn("run_start", events)
            self.assertIn("completion_check", events)
            self.assertIn("final_answer", events)
            self.assertIn("run_end", events)

            # Verify workspace artifact can be read back
            artifact = read_refined_artifact(
                cfg.workspace, "all_beauty", "must be waterproof mascara", 2, run_res.result.mode
            )
            self.assertEqual(artifact["domain"], "all_beauty")
            self.assertEqual([x["item_id"] for x in artifact["items"]], ["M01"])

    def test_harness_rule_based_zero_llm_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = Config(
                domain="all_beauty",
                workspace=root / "workspace",
                runs_dir=root / ".runs",
            )
            engine = DomainSpecificAgent(domain="all_beauty")
            harness = AgentHarness(engine=engine, config=cfg, model=None)
            run_res = harness.run_refinement(
                SAMPLE_CANDIDATES, "waterproof mascara", top_k=2, use_llm=False
            )
            self.assertTrue(run_res.completed)
            self.assertEqual(run_res.run.llm_calls, 0)
            assert run_res.result is not None
            self.assertEqual(run_res.result.execution_mode, "rule_based")

    def test_harness_empty_candidates_zero_llm_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = Config(
                domain="all_beauty",
                workspace=root / "workspace",
                runs_dir=root / ".runs",
            )
            agent = GeminiDomainAgent(MockLLM("all_beauty"), config=cfg)
            run_res = agent.run_with_harness([], "waterproof mascara", top_k=2)
            self.assertTrue(run_res.completed)
            self.assertEqual(run_res.run.llm_calls, 0)
            assert run_res.result is not None
            self.assertEqual(run_res.result.status, "no_match")

    def test_guardrails_allowlist_and_fail_closed_approval(self) -> None:
        g1 = Guardrails(allowed_tools=["lookup_domain_knowledge"])
        d_denied = g1.check("write_refined_result", {})
        self.assertFalse(d_denied.allowed)
        self.assertFalse(d_denied.needs_approval)

        g2 = Guardrails(
            allowed_tools=["write_refined_result"],
            approval_required=["write_refined_result"],
        )
        d_human = g2.check("write_refined_result", {})
        self.assertFalse(d_human.allowed)
        self.assertTrue(d_human.needs_approval)

        def broken_approver(_name: str, _args: dict) -> bool:
            raise RuntimeError("approver crashed")

        g3 = Guardrails(
            allowed_tools=["write_refined_result"],
            approval_required=["write_refined_result"],
            approver=broken_approver,
        )
        d_fail_closed = g3.check("write_refined_result", {})
        self.assertFalse(d_fail_closed.allowed)
        self.assertTrue(d_fail_closed.needs_approval)

    def test_harness_stops_needs_human_when_tool_requires_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = Config(
                domain="all_beauty",
                workspace=root / "workspace",
                runs_dir=root / ".runs",
                approval_required=frozenset({"write_refined_result"}),
            )
            agent = GeminiDomainAgent(MockLLM("all_beauty"), config=cfg)
            run_res = agent.run_with_harness(
                SAMPLE_CANDIDATES, "waterproof mascara", top_k=2
            )
            self.assertFalse(run_res.completed)
            self.assertEqual(run_res.run.reason, TerminationReason.NEEDS_HUMAN)

    def test_termination_policy_limits(self) -> None:
        cfg = Config(max_steps=2, max_tool_calls=2, max_llm_calls=1, max_repeated_tool_calls=1, max_verify_failures=2)
        policy = TerminationPolicy(cfg)
        self.assertIsNone(policy.begin_step())
        self.assertIsNone(policy.begin_step())
        stop = policy.begin_step()
        self.assertIsNotNone(stop)
        assert stop is not None
        self.assertEqual(stop.reason, TerminationReason.MAX_STEPS)

        self.assertIsNone(policy.register_llm_call())
        stop_llm = policy.register_llm_call()
        self.assertIsNotNone(stop_llm)
        assert stop_llm is not None
        self.assertEqual(stop_llm.reason, TerminationReason.BUDGET_EXHAUSTED)

        self.assertIsNone(policy.register_tool_call("t", {"a": 1}))
        stop_loop = policy.register_tool_call("t", {"a": 1})
        self.assertIsNotNone(stop_loop)
        assert stop_loop is not None
        self.assertEqual(stop_loop.reason, TerminationReason.LOOP_DETECTED)

        self.assertIsNone(policy.record_verify_failure("fail 1"))
        stop_stuck = policy.record_verify_failure("fail 2")
        self.assertIsNotNone(stop_stuck)
        assert stop_stuck is not None
        self.assertEqual(stop_stuck.reason, TerminationReason.STUCK)

    def test_sandbox_blocks_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = Sandbox(Path(tmp) / "workspace")
            with self.assertRaises(ValueError):
                sb.resolve("../outside.txt")
            with self.assertRaises(ValueError):
                sb.write_text("../escape.json", "{}")

    def test_verifier_detects_tampered_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = Config(
                domain="all_beauty",
                workspace=root / "workspace",
                runs_dir=root / ".runs",
            )
            agent = GeminiDomainAgent(MockLLM("all_beauty"), config=cfg)
            run_res = agent.run_with_harness(
                SAMPLE_CANDIDATES, "waterproof mascara", top_k=2
            )
            assert run_res.result is not None
            artifact_path = cfg.workspace / run_res.output_path
            tampered = json.loads(artifact_path.read_text(encoding="utf-8"))
            tampered["items"].append({"item_id": "HALLUCINATED_999"})
            artifact_path.write_text(json.dumps(tampered), encoding="utf-8")

            passed, detail = verify_refined_artifact(
                workspace=cfg.workspace,
                expected=run_res.result,
                query="waterproof mascara",
                top_k=2,
                eligible_ids={"M01"},
            )
            self.assertFalse(passed)
            self.assertIn("HALLUCINATED_999", detail)


if __name__ == "__main__":
    unittest.main()
