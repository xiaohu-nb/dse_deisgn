import copy
import json
import pathlib
import tempfile
import unittest

from test_core import config, TASK, FakeEvaluator
from rsi_demo.controller import run_session
from rsi_demo.decision_context import ShortTermMemory, optimizer_diagnostics
from rsi_demo.memory import ExperienceStore
from rsi_demo.optimizers import Proposers
from rsi_demo.rsi_controller import make_action
from rsi_demo.space import DesignSpace
from types import SimpleNamespace


def row(candidate, score, status="completed"):
    return {"candidate": candidate, "status": status,
            "metrics": {"edp_uj_cycle": score} if status == "completed" else None,
            "wall_seconds": 1, "cost": {"mapper_calls": 1}}


class DecisionContextTests(unittest.TestCase):
    def test_memory_windows_rejections_and_run_isolation(self):
        memory = ShortTermMemory(limit=3)
        records = [row([8, 32, 32], 100)]
        def applied(number):
            return {"type": "action_applied", "action": {"action_id": str(number), "action": "modify",
                    "payload": {}, "reason": "measured"}, "stage_id": "ga", "policy_version": "test"}
        memory.observe(applied(1), records)
        records.append(row([16, 32, 32], 80))
        memory.observe({"type": "action_rejected", "request": {"action_id": "bad", "action": "modify"},
                        "error": "out of bounds"}, records)
        memory.observe(applied(2), records)
        records.append(row([32, 32, 32], 40))
        snapshot = memory.snapshot(records)
        self.assertEqual(snapshot["entries"][0]["outcome"]["relative_improvement"], 0.2)
        self.assertEqual(snapshot["entries"][0]["outcome"]["evaluations"], 1)
        self.assertTrue(snapshot["entries"][0]["outcome"]["window_closed"])
        self.assertIsNone(snapshot["entries"][1]["outcome"])
        self.assertEqual(snapshot["entries"][2]["outcome"]["relative_improvement"], 0.5)
        memory.observe(applied(3), records)
        self.assertEqual(len(memory.snapshot(records)["entries"]), 3)
        self.assertEqual(ShortTermMemory().snapshot(records)["entries"], [])

    def test_diagnostics_use_real_proposer_and_reset_epoch(self):
        space = DesignSpace(config())
        records = [row([8, 32, 32], 100), row([16, 64, 64], 80), row([32, 128, 128], 60)]
        stage = {"stage_id": "s", "epoch": {"index": 0}, "optimizer": {"selected_id": "ga"}}
        executor = SimpleNamespace(workflow={"stages": [stage]}, search_records=records, proposers={})
        ga = optimizer_diagnostics(executor, "s", space)
        self.assertEqual(ga["elite_count"], 2)
        self.assertGreater(ga["mean_pairwise_distance"], 0)
        proposer = Proposers(space, 1)
        proposer.ask("bo", records)
        executor.proposers[("s", 0)] = proposer
        stage["optimizer"]["selected_id"] = "bo"
        bo = optimizer_diagnostics(executor, "s", space)
        self.assertTrue(bo["measurement"]["predictive_uncertainty_available"])
        self.assertGreaterEqual(bo["measurement"]["std_log_edp_max"], bo["measurement"]["std_log_edp_min"])
        stage["epoch"]["index"] = 1
        self.assertFalse(optimizer_diagnostics(executor, "s", space)["available"])

    def test_runtime_provides_bounded_evidence_and_online_memory(self):
        contexts = []
        class Inspect:
            def decide(self, context, number):
                contexts.append(copy.deepcopy(context))
                return make_action(context["workflow_spec"], context["workflow_state"], number,
                                   reason="Test measured evidence")
        with tempfile.TemporaryDirectory() as temp:
            cfg = config()
            cfg["budget"]["max_architecture_evaluations"] = 14
            result = run_session(cfg, TASK, FakeEvaluator(), ExperienceStore(pathlib.Path(temp)/"db"),
                                 pathlib.Path(temp)/"runs", mode="rsi-rule", rsi_policy=Inspect())
            self.assertEqual(result["status"], "completed_verified")
            self.assertEqual(contexts[0]["short_term_memory"]["entries"], [])
            self.assertEqual(contexts[0]["recent_observations"], [])
            self.assertTrue(any(c["short_term_memory"]["entries"] for c in contexts[1:]))
            self.assertTrue(any(c["optimizer_diagnostics"]["optimizer"] == "bo" and
                                c["optimizer_diagnostics"]["available"] for c in contexts))
            for ctx in contexts:
                self.assertLessEqual(len(ctx["recent_observations"]), 10)
                self.assertLessEqual(len(ctx["top_candidates"]), 5)
                self.assertLessEqual(len(ctx["short_term_memory"]["entries"]), 6)
                scores = [r["edp_uj_cycle"] for r in ctx["top_candidates"]]
                self.assertEqual(scores, sorted(scores))
                self.assertTrue(all(set(r["candidate"]) == {"pe_mesh", "scratchpad_kb", "accumulator_kb"}
                                    for r in ctx["recent_observations"]))
                json.dumps(ctx, allow_nan=False)
            saved = json.loads((pathlib.Path(result["directory"])/"short_term_memory.json").read_text())
            self.assertEqual(saved, result["short_term_memory"])
