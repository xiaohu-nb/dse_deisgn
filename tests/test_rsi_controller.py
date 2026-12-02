import copy
import json
import pathlib
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from test_core import TASK, FakeEvaluator, config
from rsi_demo.common import stable_hash
from rsi_demo.controller import run_session
from rsi_demo.memory import ExperienceStore
from rsi_demo.rsi_controller import (FiniteActionController, RuleRSIController, controller_settings,
                                     make_action, validate_action)
from rsi_demo.rsi_runtime import default_rsi_template
from rsi_demo.space import DesignSpace
from rsi_demo.specs import make_experiment_spec
from rsi_demo.workflow import (WorkflowExecutor, WorkflowStateBuilder, build_rsi_workflow,
                               replay_events, validate_workflow)


class FiniteControllerTests(unittest.TestCase):
    def setup_gate(self):
        cfg = config()
        cfg["budget"]["max_architecture_evaluations"] = 12
        template = {"schema_version": "1.0", "stages": [
            {"stage_id": "genetic", "optimizer": "ga", "parameters": {"mutation_rate": 0.4}, "candidate_evaluations": 6},
            {"stage_id": "bayesian", "optimizer": "bo", "parameters": {"acquisition_beta": 1.5}, "candidate_evaluations": 5}]}
        space = DesignSpace(cfg)
        evaluator = FakeEvaluator()
        experiment = make_experiment_spec("rsi-test", TASK, space.to_spec(), cfg, evaluator, "rsi-rule", 3)
        workflow = build_rsi_workflow("rsi-test", TASK, space.to_spec(), experiment, template)
        executor = WorkflowExecutor(workflow, experiment, space)
        records = []
        for candidate in [(16, 32, 64), (32, 32, 64)]:
            record = executor.evaluate(TASK, "genetic", evaluator, candidate, "unused", 10, "rsi-test")
            record.update(stage_id="genetic", optimizer_epoch=0)
            records.append(record)
        gate = FiniteActionController(executor, controller_settings(cfg))
        return gate, records, space

    def context(self, gate, records, space):
        executor = gate.executor
        state = WorkflowStateBuilder(2).build(executor.workflow, executor.stage_status,
                                             records, executor.ledger, 100)
        return gate.context("genetic", records, state, space)

    def test_modify_only_updates_applicable_bounded_parameters(self):
        gate, records, space = self.setup_gate()
        original = copy.deepcopy(gate.executor.workflow)
        context = self.context(gate, records, space)
        invalid = [{"mutation_rate": 2}, {"mutation_rate": True}, {"acquisition_beta": 1.5}, {"mapper_timeout": 99}]
        for parameters in invalid:
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                gate.apply(make_action(original, context["workflow_state"], 1, "modify", {"parameters": parameters}), context)
            self.assertEqual(gate.executor.workflow, original)
        result = gate.apply(make_action(original, context["workflow_state"], 1, "modify",
                                       {"parameters": {"mutation_rate": 0.25}}), context)
        self.assertEqual(gate.executor.workflow["stages"][0]["optimizer"]["parameters"], {"mutation_rate": 0.25})
        self.assertEqual(result["workflow_revision"], 1)
        self.assertEqual(original["workflow_revision"], 0)
        self.assertEqual(gate.executor.ledger.snapshot()["spent"], 2)

    def test_reinitialize_preserves_history_best_budget_and_no_repeat(self):
        gate, records, space = self.setup_gate()
        old_records = copy.deepcopy(records)
        old_budget = gate.executor.ledger.snapshot()
        best = min(records, key=lambda r: r["metrics"]["edp_uj_cycle"])
        context = self.context(gate, records, space)
        action = make_action(gate.executor.workflow, context["workflow_state"], 1, "reinitialize",
                             {"strategy": "incumbent_neighbors", "initial_candidates": 2})
        gate.apply(action, context)
        candidate, proposal = gate.propose("genetic", records, best)
        self.assertNotIn(candidate, [tuple(r["candidate"]) for r in records])
        self.assertEqual(proposal["strategy"], "incumbent_neighbors")
        self.assertEqual(gate.executor.workflow["stages"][0]["epoch"]["index"], 1)
        self.assertEqual(records, old_records)
        self.assertEqual(gate.executor.ledger.snapshot(), old_budget)
        self.assertEqual(context["incumbent"], best)

    def test_reallocate_conserves_total_and_can_transfer_all_remaining(self):
        gate, records, space = self.setup_gate()
        context = self.context(gate, records, space)
        action = make_action(gate.executor.workflow, context["workflow_state"], 1, "reallocate",
                             {"source_stage": "genetic", "target_stage": "bayesian", "amount": 4})
        gate.apply(action, context)
        budget = gate.executor.ledger.snapshot()
        self.assertEqual(budget["stage_limits"], {"genetic": 2, "bayesian": 9, "verify": 1})
        self.assertEqual((budget["total"], budget["spent"], budget["available"]), (12, 2, 10))
        validate_workflow(gate.executor.workflow, gate.executor.experiment)

    def test_illegal_transfers_are_atomic_and_never_touch_verification(self):
        cases = [("genetic", "bayesian", 5), ("verify", "genetic", 1),
                 ("bayesian", "verify", 1), ("genetic", "genetic", 1),
                 ("genetic", "bayesian", True), ("genetic", "bayesian", -1)]
        for source, target, amount in cases:
            with self.subTest(source=source, target=target, amount=amount):
                gate, records, space = self.setup_gate()
                context = self.context(gate, records, space)
                before = (copy.deepcopy(gate.executor.workflow), gate.executor.ledger.snapshot())
                with self.assertRaises(ValueError):
                    gate.apply(make_action(gate.executor.workflow, context["workflow_state"], 1, "reallocate",
                        {"source_stage": source, "target_stage": target, "amount": amount}), context)
                self.assertEqual((gate.executor.workflow, gate.executor.ledger.snapshot()), before)

    def test_transfer_races_with_reservation_cannot_overdraw(self):
        gate, _, _ = self.setup_gate()
        ledger = gate.executor.ledger
        def reserve(_):
            return ledger.reserve("genetic")
        def transfer():
            try:
                ledger.reallocate("genetic", "bayesian", 4)
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = [pool.submit(reserve, i) for i in range(20)] + [pool.submit(transfer)]
            results = [j.result() for j in jobs]
        snapshot = ledger.snapshot()
        self.assertEqual(sum(snapshot["stage_limits"].values()), 12)
        self.assertLessEqual(snapshot["stage_spent"]["genetic"] + snapshot["stage_reserved"]["genetic"],
                             snapshot["stage_limits"]["genetic"])
        self.assertEqual(snapshot["spent"] + snapshot["reserved"] + snapshot["available"], 12)

    def test_switch_advances_only_and_does_not_transfer_budget(self):
        gate, records, space = self.setup_gate()
        context = self.context(gate, records, space)
        for target in ("genetic", "verify", "not-registered"):
            with self.assertRaises(ValueError):
                gate.apply(make_action(gate.executor.workflow, context["workflow_state"], 1, "switch",
                                       {"target_stage": target}), context)
        before = gate.executor.ledger.snapshot()
        result = gate.apply(make_action(gate.executor.workflow, context["workflow_state"], 1, "switch",
                                       {"target_stage": "bayesian"}), context)
        self.assertEqual(result["effect"], "switch")
        self.assertEqual(gate.executor.stage_status, {"genetic": "stopped", "bayesian": "running", "verify": "pending"})
        self.assertEqual(gate.executor.next_search_stage(), "bayesian")
        self.assertEqual(gate.executor.ledger.snapshot(), before)
        new_context = gate.context("bayesian", records, context["workflow_state"], space)
        self.assertNotIn("reallocate", new_context["allowed_actions"])

    def test_stale_duplicate_and_busy_actions_are_rejected(self):
        gate, records, space = self.setup_gate()
        context = self.context(gate, records, space)
        action = make_action(gate.executor.workflow, context["workflow_state"], 1)
        bad = {**action, "state_fingerprint": "0" * 64}
        with self.assertRaisesRegex(ValueError, "stale"):
            gate.apply(bad, context)
        gate.apply(action, context)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            gate.apply(action, context)
        context = self.context(gate, records, space)
        action = make_action(gate.executor.workflow, context["workflow_state"], 2)
        token = gate.executor.ledger.reserve("genetic")
        with self.assertRaisesRegex(ValueError, "stale budget"):
            gate.apply({**action, "action_id": "action-2"}, context)
        gate.executor.ledger.release(token)

    def test_direct_executor_stop_closes_future_search_but_allows_incumbent_verification(self):
        gate, records, space = self.setup_gate()
        executor = gate.executor
        context = self.context(gate, records, space)
        incumbent = executor.incumbent
        events = []
        executor.on_event = events.append
        outcome = executor.apply_action(make_action(executor.workflow, context["workflow_state"], 1, "stop"), context)
        self.assertEqual(outcome["effect"], "stop")
        self.assertEqual(executor.stage_status, {"genetic": "stopped", "bayesian": "skipped", "verify": "pending"})
        self.assertIsNone(executor.next_search_stage())
        for stage_id in ("genetic", "bayesian"):
            self.assertIsNone(executor.ledger.reserve(stage_id))
            with self.assertRaises(ValueError):
                executor.propose(stage_id)
        self.assertEqual(executor.incumbent, incumbent)
        self.assertEqual([e["type"] for e in events], ["workflow_revision", "action_applied"])
        self.assertEqual(events[0]["stage_status"], executor.stage_status)
        self.assertEqual(executor.ledger.snapshot()["spent"], 2)
        verification = executor.evaluate(TASK, "verify", FakeEvaluator(), incumbent["candidate"],
                                         "unused", 10, "rsi-test", chosen_rows=incumbent["rows"])
        self.assertEqual(verification["status"], "completed")
        self.assertEqual(executor.ledger.snapshot()["spent"], 3)

    def test_direct_executor_modify_changes_real_proposer_parameters(self):
        gate, records, space = self.setup_gate()
        executor = gate.executor
        context = self.context(gate, records, space)
        executor.apply_action(make_action(executor.workflow, context["workflow_state"], 1, "modify",
                                          {"parameters": {"mutation_rate": 0.7}}), context)
        from rsi_demo.optimizers import Proposers
        original = Proposers.ask
        observed = []
        def observe(proposer, method, history, mutation_rate, acquisition_beta):
            observed.append((method, len(history), mutation_rate))
            return original(proposer, method, history, mutation_rate, acquisition_beta)
        with patch.object(Proposers, "ask", observe):
            executor.propose("genetic")
        self.assertEqual(observed, [("ga", 2, 0.7)])

    def test_executor_recomputes_permissions_ignoring_forged_allowed_actions(self):
        gate, records, space = self.setup_gate()
        context = self.context(gate, records, space)
        executor = gate.executor
        executor.apply_action(make_action(executor.workflow, context["workflow_state"], 1, "modify",
                                          {"parameters": {"mutation_rate": 0.25}}), context)
        context = self.context(gate, records, space)
        context["allowed_actions"].append("reinitialize")
        context["stage_evaluations"] = 500
        with self.assertRaisesRegex(ValueError, "authoritative"):
            executor.apply_action(make_action(executor.workflow, context["workflow_state"], 2, "reinitialize",
                                              {"strategy": "global_random", "initial_candidates": 1}), context)
        self.assertEqual(executor.workflow["stages"][0]["epoch"]["index"], 0)

    def test_action_commit_rejects_racing_reservation_without_partial_mutation(self):
        gate, records, space = self.setup_gate()
        executor = gate.executor
        context = self.context(gate, records, space)
        before = copy.deepcopy(executor.workflow)
        commit = executor.ledger.commit_action
        tokens = []
        def raced(*args):
            tokens.append(executor.ledger.reserve("genetic"))
            return commit(*args)
        with patch.object(executor.ledger, "commit_action", raced), self.assertRaisesRegex(ValueError, "stale budget"):
            executor.apply_action(make_action(executor.workflow, context["workflow_state"], 1, "reallocate",
                {"source_stage": "genetic", "target_stage": "bayesian", "amount": 1}), context)
        self.assertEqual(executor.workflow, before)
        self.assertEqual(executor.action_history, [])
        self.assertEqual(executor.ledger.stage_limits, {"genetic": 6, "bayesian": 5, "verify": 1})
        executor.ledger.release(tokens[0])

    def test_executor_rejects_actions_while_native_call_is_active(self):
        import threading
        gate, records, space = self.setup_gate()
        executor = gate.executor
        context = self.context(gate, records, space)
        entered, release = threading.Event(), threading.Event()
        class Blocking(FakeEvaluator):
            def evaluate(self, *args, **kwargs):
                entered.set()
                if not release.wait(10):
                    raise RuntimeError("test worker timed out")
                return super().evaluate(*args, **kwargs)
        with ThreadPoolExecutor(max_workers=1) as pool:
            running = pool.submit(executor.evaluate, TASK, "genetic", Blocking(), (64, 32, 64), "unused", 10, "rsi-test")
            self.assertTrue(entered.wait(5))
            try:
                with self.assertRaisesRegex(ValueError, "busy"):
                    executor.apply_action(make_action(executor.workflow, context["workflow_state"], 1, "stop"), context)
            finally:
                release.set()
            self.assertEqual(running.result()["status"], "completed")
        self.assertEqual(executor.workflow["workflow_revision"], 0)

    def test_recording_failure_after_commit_is_fatal_not_a_rejected_action(self):
        from rsi_demo.executor_actions import ActionPersistenceError
        gate, records, space = self.setup_gate()
        executor = gate.executor
        context = self.context(gate, records, space)
        def broken_recorder(event):
            raise ValueError("injected write failure")
        executor.on_event = broken_recorder
        with self.assertRaises(ActionPersistenceError):
            executor.apply_action(make_action(executor.workflow, context["workflow_state"], 1, "reallocate",
                {"source_stage": "genetic", "target_stage": "bayesian", "amount": 1}), context)
        self.assertEqual(executor.workflow["workflow_revision"], 1)
        self.assertEqual(executor.ledger.stage_limits["genetic"], 5)
        self.assertEqual(len(executor.action_history), 1)

    def test_next_stage_reads_live_reallocated_budget_and_rejects_closed_transfers(self):
        gate, records, space = self.setup_gate()
        executor = gate.executor
        context = self.context(gate, records, space)
        executor.apply_action(make_action(executor.workflow, context["workflow_state"], 1, "reallocate",
            {"source_stage": "genetic", "target_stage": "bayesian", "amount": 4}), context)
        self.assertEqual(executor.next_search_stage(), "bayesian")
        self.assertEqual(executor.stage_status["genetic"], "completed")
        self.assertIsNone(executor.ledger.reserve("genetic"))
        with self.assertRaisesRegex(ValueError, "closed"):
            executor.ledger.reallocate("bayesian", "genetic", 1)

    def test_verification_rejects_unmeasured_candidate_after_stop(self):
        gate, records, space = self.setup_gate()
        executor = gate.executor
        context = self.context(gate, records, space)
        executor.apply_action(make_action(executor.workflow, context["workflow_state"], 1, "stop"), context)
        with self.assertRaisesRegex(ValueError, "measured incumbent"):
            executor.evaluate(TASK, "verify", FakeEvaluator(), (128, 32, 64), "unused", 10,
                              "rsi-test", chosen_rows=[])
        self.assertEqual(executor.ledger.spent["verify"], 0)

    def test_cooldown_and_restart_cap_masks_actions(self):
        gate, records, space = self.setup_gate()
        context = self.context(gate, records, space)
        gate.apply(make_action(gate.executor.workflow, context["workflow_state"], 1, "reinitialize",
                              {"strategy": "global_random", "initial_candidates": 1}), context)
        fresh = self.context(gate, records, space)
        self.assertEqual(fresh["allowed_actions"], ["continue", "stop"])
        gate.last_change_at["genetic"] = -10
        fresh = self.context(gate, records, space)
        self.assertNotIn("reinitialize", fresh["allowed_actions"])

    def test_action_schema_rejects_commands_extra_fields_and_bad_payloads(self):
        gate, records, space = self.setup_gate()
        context = self.context(gate, records, space)
        action = make_action(gate.executor.workflow, context["workflow_state"], 1)
        cases = [{**action, "command": "anything"}, {**action, "action": "run_shell"},
                 {**action, "payload": {"reset_budget": True}}, {**action, "based_on_revision": True},
                 {**action, "action": "reinitialize", "payload": {"strategy": "global_random", "initial_candidates": 9}}]
        for bad in cases:
            with self.assertRaises(ValueError):
                validate_action(bad)

    def test_rule_uses_failure_stagnation_and_wall_evidence(self):
        gate, records, space = self.setup_gate()
        context = self.context(gate, records, space)
        policy = RuleRSIController()
        self.assertEqual(policy.decide(context, 1)["action"], "modify")
        context["stage_recent_failure_rate"] = 1.0
        self.assertEqual(policy.decide(context, 1)["action"], "reinitialize")
        context["stage_recent_failure_rate"] = 0.0
        context["stage_stagnant"] = True
        self.assertEqual(policy.decide(context, 1)["action"], "switch")
        context["workflow_state"]["remaining_wall_seconds"] = 0.01
        context["remaining_search_wall_seconds"] = 0.01
        self.assertEqual(policy.decide(context, 1)["action"], "stop")

    def test_all_actions_in_one_run_preserve_incumbent_and_replay_every_snapshot(self):
        class Scripted:
            def decide(self, context, number):
                stage, count = context["stage_id"], context["stage_evaluations"]
                action, payload = "continue", {}
                if stage == "genetic":
                    if count == 2:
                        action, payload = "modify", {"parameters": {"mutation_rate": 0.25}}
                    elif count == 4:
                        action, payload = "reinitialize", {"strategy": "global_random", "initial_candidates": 2}
                    elif count == 6:
                        if "reallocate" in context["allowed_actions"]:
                            action, payload = "reallocate", {"source_stage": "genetic", "target_stage": "bayesian", "amount": 2}
                        else:
                            action, payload = "switch", {"target_stage": "bayesian"}
                elif count == 2:
                    action = "stop"
                return make_action(context["workflow_spec"], context["workflow_state"], number, action, payload)
        cfg = config()
        cfg["budget"]["max_architecture_evaluations"] = 14
        template = {"schema_version": "1.0", "stages": [
            {"stage_id": "genetic", "optimizer": "ga", "candidate_evaluations": 10},
            {"stage_id": "bayesian", "optimizer": "bo", "candidate_evaluations": 3}]}
        with tempfile.TemporaryDirectory() as folder:
            result = run_session(cfg, TASK, FakeEvaluator(), ExperienceStore(pathlib.Path(folder)/"db"),
                                 folder, mode="rsi-rule", workflow_template=template, rsi_policy=Scripted())
            self.assertEqual(result["status"], "completed_verified")
            self.assertEqual({a["action"]["action"] for a in result["rsi_actions"]},
                             {"continue", "modify", "reinitialize", "reallocate", "switch", "stop"})
            self.assertEqual(result["budget_ledger"]["stage_limits"], {"genetic": 8, "bayesian": 5, "verify": 1})
            self.assertEqual(result["budget_ledger"]["stage_spent"], {"genetic": 6, "bayesian": 2, "verify": 1})
            self.assertEqual(result["workflow_state"]["stage_status"], {"genetic": "stopped", "bayesian": "stopped", "verify": "completed"})
            self.assertEqual(result["best"]["metrics"]["edp_uj_cycle"],
                             min(r["metrics"]["edp_uj_cycle"] for r in result["evaluations"]))
            self.assertEqual(len({r["candidate_id"] for r in result["evaluations"]}), 8)
            self.assertEqual([r["optimizer_epoch"] for r in result["evaluations"][:6]], [0, 0, 0, 0, 1, 1])
            events = [json.loads(line) for line in (pathlib.Path(result["directory"])/"events.jsonl").read_text().splitlines()]
            for i, event in enumerate(events):
                if event["type"] == "state_snapshot":
                    replayed = replay_events(events[:i+1], result["experiment_spec"], cfg["controller"]["batch_size"])
                    self.assertEqual(replayed["workflow_state"], event["state"])
            self.assertEqual(len(list((pathlib.Path(result["directory"])/"workflow_revisions").glob("*.json"))),
                             result["workflow_spec"]["workflow_revision"] + 1)

    def test_closed_stage_cannot_complete_with_reserved_work(self):
        gate, records, space = self.setup_gate()
        executor = gate.executor
        token = executor.ledger.reserve("genetic")
        with self.assertRaisesRegex(ValueError, "reserved or active"):
            executor.complete_stage("genetic")
        self.assertEqual(executor.stage_status["genetic"], "running")
        executor.ledger.release(token)
        executor.complete_stage("genetic")
        self.assertIsNone(executor.ledger.reserve("genetic"))

    def test_executor_rejects_context_after_continue_even_without_revision_change(self):
        gate, records, space = self.setup_gate()
        executor = gate.executor
        context = self.context(gate, records, space)
        executor.apply_action(make_action(executor.workflow, context["workflow_state"], 1), context)
        with self.assertRaisesRegex(ValueError, "stale RSI action"):
            executor.apply_action(make_action(executor.workflow, context["workflow_state"], 2), context)
        self.assertEqual(executor.workflow["workflow_revision"], 0)
        self.assertEqual(len(executor.action_history), 1)

    def test_invalid_policy_falls_back_without_consuming_extra_evaluations(self):
        class Invalid:
            def decide(self, context, number):
                return make_action(context["workflow_spec"], context["workflow_state"], number, "run_shell")
        with tempfile.TemporaryDirectory() as folder:
            result = run_session(config(), TASK, FakeEvaluator(), ExperienceStore(pathlib.Path(folder)/"db"),
                                 folder, mode="rsi-rule", rsi_policy=Invalid())
        self.assertEqual(result["status"], "completed_verified")
        self.assertEqual(result["rsi_cost"]["rejected_actions"], 3)
        self.assertLessEqual(result["architecture_calls"], 8)

    def test_stop_before_observations_skips_verification_without_charging(self):
        class Stop:
            def decide(self, context, number):
                return make_action(context["workflow_spec"], context["workflow_state"], number, "stop")
        with tempfile.TemporaryDirectory() as folder:
            result = run_session(config(), TASK, FakeEvaluator(), ExperienceStore(pathlib.Path(folder)/"db"),
                                 folder, mode="rsi-rule", rsi_policy=Stop())
        self.assertEqual(result["architecture_calls"], 0)
        self.assertEqual(result["status"], "no_valid_candidate")
        self.assertEqual(result["workflow_state"]["stage_status"]["verify"], "skipped")

    def test_rule_run_handles_all_failures_without_losing_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            result = run_session(config(), TASK, FakeEvaluator(fail=True), ExperienceStore(pathlib.Path(folder)/"db"),
                                 folder, mode="rsi-rule")
        self.assertEqual(result["status"], "no_valid_candidate")
        self.assertEqual(result["budget_ledger"]["spent"], len(result["evaluations"]))
        self.assertEqual(result["budget_ledger"]["active_calls"], 0)
        self.assertEqual(result["budget_ledger"]["stage_spent"]["verify"], 0)

    def test_default_plans_fit_budget_and_invalid_settings_fail_early(self):
        for maximum in range(4, 20):
            template = default_rsi_template(maximum)
            self.assertEqual(sum(s["candidate_evaluations"] for s in template["stages"]) + 1, maximum)
        for setting in ({"decision_interval": 0}, {"decision_interval": True}, {"failure_threshold": 2}, {"shell": "run"}):
            with self.assertRaises(ValueError):
                controller_settings({"rsi_controller": setting})

    def test_matched_fixed_runtime_keeps_same_seeds_when_no_rule_action_triggers(self):
        results = []
        for mode in ("rsi-rule", "rsi-fixed"):
            with tempfile.TemporaryDirectory() as folder:
                cfg = config()
                cfg["rsi_controller"] = {"min_stage_evaluations": 100}
                result = run_session(cfg, TASK, FakeEvaluator(), ExperienceStore(pathlib.Path(folder)/"db"),
                                     folder, mode=mode, seed=7)
                results.append(result)
        self.assertEqual([r["candidate"] for r in results[0]["evaluations"]],
                         [r["candidate"] for r in results[1]["evaluations"]])
        self.assertEqual(results[1]["workflow_spec"]["workflow_revision"], 0)
        self.assertTrue(all(a["action"]["action"] == "continue" for a in results[1]["rsi_actions"]))

    def test_action_followup_is_saved_as_unvalidated_strategy_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            store = ExperienceStore(pathlib.Path(folder)/"db")
            result = run_session(config(), TASK, FakeEvaluator(), store, folder, mode="rsi-rule")
            entry = next(e for e in store.all() if e["id"] == result["run_id"])
            evidence = entry["strategy_experience"]
            self.assertEqual(evidence["status"], "candidate_unvalidated")
            self.assertEqual(evidence["evaluator_protocol_hash"], result["evaluator_hash"])
            self.assertTrue(all("followup_observation" in a for a in evidence["actions"]))
            events = [json.loads(line) for line in (pathlib.Path(result["directory"])/"events.jsonl").read_text().splitlines()]
            self.assertEqual(len([e for e in events if e["type"] == "action_followup"]), len(result["rsi_actions"]))

    def test_exception_and_invalid_nonfinite_policy_have_bounded_fallback(self):
        class Broken:
            def decide(self, context, number):
                raise RuntimeError("policy down")
        class Nonfinite:
            def decide(self, context, number):
                return make_action(context["workflow_spec"], context["workflow_state"], number,
                                   "modify", {"parameters": {"mutation_rate": float("nan")}})
        for policy in (Broken(), Nonfinite()):
            with self.subTest(policy=type(policy).__name__), tempfile.TemporaryDirectory() as folder:
                result = run_session(config(), TASK, FakeEvaluator(), ExperienceStore(pathlib.Path(folder)/"db"),
                                     folder, mode="rsi-rule", rsi_policy=policy)
                self.assertEqual(result["status"], "completed_verified")
                self.assertLessEqual(result["architecture_calls"], 8)
                self.assertLessEqual(result["rsi_cost"]["policy_calls"], 10)

    def test_evaluator_exception_still_leaves_charge_and_replayable_state(self):
        class BrokenEvaluator(FakeEvaluator):
            def evaluate(self, *args, **kwargs):
                raise RuntimeError("native failure")
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "native failure"):
                run_session(config(), TASK, BrokenEvaluator(), ExperienceStore(pathlib.Path(folder)/"db"),
                            pathlib.Path(folder)/"runs", mode="rsi-rule")
            directory = next((pathlib.Path(folder)/"runs").iterdir())
            result = json.loads((directory/"summary.json").read_text())
            self.assertEqual(result["budget_ledger"]["spent"], 1)
            self.assertEqual(result["budget_ledger"]["unknown_tool_cost_calls"], 1)
            self.assertEqual(result["workflow_state"]["stage_status"]["warmup"], "failed")
            events = [json.loads(line) for line in (directory/"events.jsonl").read_text().splitlines()]
            self.assertEqual(replay_events(events, result["experiment_spec"], 2)["workflow_state"], result["workflow_state"])

    def test_slow_proposal_never_dispatches_using_a_stale_wall_allowance(self):
        class Clock:
            current = 0.0
        clk = Clock()
        original = WorkflowExecutor.propose
        def slow_proposal(executor, *args):
            result = original(executor, *args)
            clk.current += 8
            return result
        cfg = config()
        cfg["budget"]["wall_seconds"] = 10
        evaluator = FakeEvaluator()
        with tempfile.TemporaryDirectory() as folder, \
             patch("rsi_demo.rsi_runtime.time.monotonic", lambda: clk.current), \
             patch.object(WorkflowExecutor, "propose", slow_proposal):
            result = run_session(cfg, TASK, evaluator, ExperienceStore(pathlib.Path(folder)/"db"),
                                 folder, mode="rsi-rule")
        self.assertEqual(evaluator.calls, [])
        self.assertEqual(result["architecture_calls"], 0)
        self.assertEqual(result["decisions"][0]["execution_status"], "not_started")
        self.assertEqual(result["rsi_cost"]["proposal_wall_seconds"], 8)

    def test_zero_budget_future_stage_is_skipped_after_explicit_transfer(self):
        class TransferFuture:
            def decide(self, context, number):
                if context["stage_id"] == "genetic" and "reallocate" in context["allowed_actions"]:
                    amount = context["workflow_state"]["budget"]["stage_limits"]["bayesian"]
                    if amount:
                        return make_action(context["workflow_spec"], context["workflow_state"], number,
                                           "reallocate", {"source_stage": "bayesian", "target_stage": "genetic", "amount": amount})
                return make_action(context["workflow_spec"], context["workflow_state"], number)
        with tempfile.TemporaryDirectory() as folder:
            result = run_session(config(), TASK, FakeEvaluator(), ExperienceStore(pathlib.Path(folder)/"db"),
                                 folder, mode="rsi-rule", rsi_policy=TransferFuture())
        self.assertEqual(result["workflow_state"]["stage_status"]["bayesian"], "skipped")
        self.assertEqual(result["budget_ledger"]["stage_limits"]["bayesian"], 0)
        self.assertEqual(result["budget_ledger"]["spent"], 8)


if __name__ == "__main__":
    unittest.main()
