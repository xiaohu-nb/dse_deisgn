import copy
import pathlib
import tempfile
import unittest

from test_core import config, TASK, FakeEvaluator
from rsi_demo.controller import run_session
from rsi_demo.memory import ExperienceStore
from rsi_demo.rsi_controller import make_action
from rsi_demo.space import DesignSpace
from scripts.compare_rsi_strategies import coverage_design, trial_config, BOUNDARIES


class StrategyComparisonTests(unittest.TestCase):
    def test_paired_coverage_and_budget_templates(self):
        space = DesignSpace(config())
        for seed in (0, 1, 2):
            design = coverage_design(space, seed)
            self.assertEqual(len({tuple(v) for v in design}), 8)
            self.assertTrue(all(space.valid(v) for v in design))
            for index, axis in enumerate(space.axes):
                values = {v[index] for v in design}
                self.assertIn(min(axis), values)
                self.assertIn(max(axis), values)
            for group in "ABCDEF":
                cfg, template, mode = trial_config(config(), group, seed, 1000+seed)
                self.assertEqual(cfg["initial_design"], design)
                self.assertEqual(sum(s["candidate_evaluations"] for s in template["stages"]), 50)
                self.assertEqual(cfg["budget"]["max_architecture_evaluations"], 51)
                self.assertEqual(cfg["evaluator"]["mapping_samples"], 100)
                self.assertEqual(cfg["decision_schedule"], BOUNDARIES)

    def test_exact_online_decision_boundaries_across_stage_transition(self):
        cfg, template, _ = trial_config(config(), "D", 0, 1000)
        observed = []
        class Keep:
            def decide(self, context, number):
                observed.append(context["workflow_state"]["candidate_evaluations"])
                return make_action(context["workflow_spec"], context["workflow_state"], number)
        with tempfile.TemporaryDirectory() as temp:
            summary = run_session(cfg, TASK, FakeEvaluator(), ExperienceStore(pathlib.Path(temp)/"db"),
                                  temp, mode="rsi-rule", rsi_policy=Keep(), workflow_template=template)
        self.assertEqual(observed, BOUNDARIES)
        self.assertEqual([r["candidate"] for r in summary["evaluations"][:8]], cfg["initial_design"])
        self.assertEqual(len(summary["evaluations"]), 50)
        self.assertEqual(summary["budget_ledger"]["spent"], 51)
        self.assertEqual(len({tuple(r["candidate"]) for r in summary["evaluations"]}), 50)
        self.assertEqual(summary["workflow_spec"]["initialization"]["strategy"], "coverage_design")
