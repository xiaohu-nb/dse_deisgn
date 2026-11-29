import json
import pathlib
import tempfile
import unittest
import contextlib
import io
import types
from unittest.mock import patch

import yaml

from rsi_demo.common import ROOT
from rsi_demo.controller import choose_action, run_session
from rsi_demo.memory import ExperienceStore
from rsi_demo.llm_controller import DeepSeekSelector
from rsi_demo.optimizers import Proposers
from rsi_demo.space import DesignSpace
from rsi_demo.specs import make_evaluation_record, make_experiment_spec, validate_task_spec
from rsi_demo.worker import main as run_worker, parse_stats


def config():
    return yaml.safe_load((ROOT / "configs/demo.yaml").read_text())


def row(candidate, score, optimizer="random"):
    return {"status": "completed", "candidate": list(candidate), "metrics": {"edp_uj_cycle": score},
            "rows": [], "optimizer": optimizer, "mapper_invocations": 1, "model_invocations": 0}


TASK = {"schema_version": "1.0", "id": "unit-only", "task_id": "unit-only",
        "representation": "DOSA.unique_layer_multiset.v1", "features": {"total_macs": 100,
        "mean_channels": 20, "matrix_fraction": 0}, "layers": [{"name": "test"}], "fingerprint": "a" * 64}


class FakeEvaluator:
    """Only used in unit tests; never registered as a real backend."""
    protocol_hash = "a" * 64
    protocol = {"test_only": True}
    name = "fake-test"

    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def evaluate(self, task, candidate, directory, remaining_seconds, chosen_rows=None, experiment_id=None):
        self.calls.append({"candidate": candidate, "verify": chosen_rows is not None})
        if self.fail:
            result = {"status": "failed", "metrics": None, "rows": [], "error": "intentional failure",
                      "mapper_invocations": 1, "model_invocations": 0, "wall_seconds": 0.1}
        else:
            score = float(sum(candidate))
            result = {"status": "completed", "metrics": {"cycles": score, "energy_uj": 1.0,
                      "edp_uj_cycle": score}, "rows": [], "error": None,
                      "mapper_invocations": 1, "model_invocations": 0, "wall_seconds": 0.1}
        if chosen_rows is not None:
            result.update(mapper_invocations=0, model_invocations=1)
        return make_evaluation_record(result, candidate, DesignSpace(config()), "test-run",
                                      experiment_id or "test-run", self, chosen_rows is not None)


class CoreTests(unittest.TestCase):
    def test_budget_reserves_verification_and_counts_failed_calls(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as folder:
                cfg = config()
                cfg["budget"]["max_architecture_evaluations"] = 5
                fake = FakeEvaluator(fail)
                s = run_session(cfg, TASK, fake, ExperienceStore(pathlib.Path(folder) / "db"),
                                pathlib.Path(folder) / "runs")
                self.assertEqual(len(s["evaluations"]), 4)
                self.assertLessEqual(s["architecture_calls"], 5)
                self.assertEqual(len(fake.calls), 4 if fail else 5)
                self.assertEqual(s["status"], "no_valid_candidate" if fail else "completed_verified")
                if not fail:
                    self.assertTrue(fake.calls[-1]["verify"])
                    self.assertEqual(list(fake.calls[-1]["candidate"]), s["best"]["candidate"])

    def test_wall_deadline_stops_search_then_reserves_verification(self):
        class Clock:
            current = 0
            def tick(self):
                return self.current
        clk = Clock()
        class SlowFake(FakeEvaluator):
            def evaluate(self, *args, **kwargs):
                result = super().evaluate(*args, **kwargs)
                clk.current += 60
                return result
        with tempfile.TemporaryDirectory() as folder, patch("rsi_demo.controller.time.monotonic", clk.tick):
            cfg = config()
            cfg["budget"]["wall_seconds"] = 100
            fake = SlowFake()
            s = run_session(cfg, TASK, fake, ExperienceStore(pathlib.Path(folder)/"db"), folder)
            self.assertEqual(len(s["evaluations"]), 2)
            self.assertEqual(s["architecture_calls"], 2)
            self.assertEqual(s["status"], "unverified")

    def test_all_proposals_obey_constraints_and_do_not_repeat(self):
        cfg = config()
        cfg["constraints"]["max_total_memory_kb"] = 512
        space = DesignSpace(cfg)
        p = Proposers(space, 1)
        history = []
        for method in ["random"]*3 + ["ga"]*5 + ["bo"]*3:
            candidate, metadata = p.ask(method, history)
            self.assertTrue(space.valid(candidate))
            self.assertNotIn(candidate, [tuple(r["candidate"]) for r in history])
            history.append(row(candidate, sum(candidate)))
        self.assertEqual(metadata["training_points"], 10)
        cfg["constraints"]["unknown"] = 1
        with self.assertRaises(ValueError):
            DesignSpace(cfg)

    def test_memory_retrieves_architectures_not_historical_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            store = ExperienceStore(pathlib.Path(folder)/"db")
            base = {"features": TASK["features"], "candidate": [16, 32, 32], "evaluator_hash": "old"}
            store.put("old", "historical_prior", base)
            store.put("unverified", "session", {**base, "verified": False})
            store.put("infeasible", "historical_prior", {**base, "candidate": [999, 32, 32]})
            found = store.retrieve(TASK, "new", DesignSpace(config()))
            self.assertEqual([x["id"] for x in found], ["old"])
            self.assertFalse(found[0]["same_evaluator_protocol"])
            self.assertIn("re-evaluate", found[0]["use"])

    def test_controller_reacts_to_failure_and_stagnation(self):
        history = [row([16, 32, 32], 10)] * 6
        self.assertEqual(choose_action("adaptive", history, config(), 20)["optimizer"], "bo")
        history[-1] = {"status": "failed"}
        self.assertEqual(choose_action("adaptive", history, config(), 20)["optimizer"], "random")

    def test_low_wall_budget_changes_strategy(self):
        history = [{**row([16, 32, 32], 10), "wall_seconds": 4}] * 6
        action = choose_action("adaptive", history, config(), 5)
        self.assertEqual(action["optimizer"], "ga")
        self.assertEqual(action["mutation_rate"], 0.25)

    def test_worker_weighted_network_score_and_no_partial_score(self):
        for fail_second in (False, True):
            with self.subTest(fail_second=fail_second), tempfile.TemporaryDirectory() as folder:
                folder = pathlib.Path(folder)
                request = {"dosa_root": str(folder), "directory": str(folder), "candidate": [16, 32, 32],
                           "evaluator": config()["evaluator"], "kind": "verify", "model_binary": "fake-only",
                           "task": {"layers": [{"name": "a", "path": "a.yaml", "count": 3},
                                               {"name": "b", "path": "b.yaml", "count": 2}]},
                           "chosen_rows": [{"mapping_path": "a.map.yaml"}, {"mapping_path": "b.map.yaml"}]}
                (folder/"request.json").write_text(json.dumps(request))
                hw = types.ModuleType("dataset.hw")
                hw.init_hw_config = lambda *args: types.SimpleNamespace(arch_path="fake-arch.yaml")
                def native(command, cwd, **kwargs):
                    second = command[-1] == "b.yaml"
                    if second and fail_second:
                        return types.SimpleNamespace(returncode=7)
                    (pathlib.Path(cwd)/"timeloop-model.stats.txt").write_text(
                        "Cycles: 20\nEnergy: 4 uJ\n" if second else "Cycles: 10\nEnergy: 2 uJ\n")
                    return types.SimpleNamespace(returncode=0)
                with patch.dict("sys.modules", {"dataset.hw": hw}), patch("rsi_demo.worker.subprocess.run", native), contextlib.redirect_stdout(io.StringIO()):
                    code = run_worker(folder/"request.json")
                result = json.loads((folder/"native_result.json").read_text())
                self.assertEqual(result["model_invocations"], 2)
                if fail_second:
                    self.assertEqual(code, 2)
                    self.assertIsNone(result["metrics"])
                    self.assertEqual(len(result["rows"]), 1)
                else:
                    self.assertEqual(code, 0)
                    self.assertEqual(result["metrics"], {"cycles": 70, "energy_uj": 14, "edp_uj_cycle": 980})

    def test_units_parse_and_reject_incomplete_native_results(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder)/"stats"
            path.write_text("Cycles: 100\nEnergy: 2.5 uJ\n")
            self.assertEqual(parse_stats(path), {"cycles": 100.0, "energy_uj": 2.5})
            path.write_text("Cycles: 100\n")
            with self.assertRaises(ValueError):
                parse_stats(path)

    def test_task_count_accepts_integer_and_mapping_forms(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            (root / "dataset/workloads/x").mkdir(parents=True)
            (root / "dataset/workloads/x/unique_layers.yaml").write_text("[a, b]\n")
            problem = {"problem": {k: 1 for k in ["R", "S", "P", "Q", "C", "K", "N", "Wstride", "Hstride", "Wdilation", "Hdilation"]}}
            (root / "dataset/workloads/x/a.yaml").write_text(yaml.safe_dump(problem))
            (root / "dataset/workloads/x/b.yaml").write_text(yaml.safe_dump(problem))
            (root / "dataset/workloads/x/layer_count.yaml").write_text("'1_1_1_1_1_1_1_1_1_1_1': 2\n")
            from rsi_demo.task import load_task
            loaded = load_task(root, "x")
            self.assertEqual(sum(x["count"] for x in loaded["layers"]), 4)
            self.assertEqual(loaded["schema_version"], "1.0")
            self.assertEqual(loaded["task_id"], "x")
            self.assertEqual(len(loaded["fingerprint"]), 64)
            validate_task_spec(loaded)
            self.assertNotEqual(loaded["fingerprint"], "a" * 64)
            tampered = dict(loaded, fingerprint="0" * 64)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                validate_task_spec(tampered)

    def test_versioned_specs_and_named_design_candidates(self):
        cfg = config()
        space = DesignSpace(cfg)
        candidate = (16, 32, 64)
        named = space.candidate_to_dict(candidate)
        self.assertEqual(named, {"pe_mesh": 16, "scratchpad_kb": 32, "accumulator_kb": 64})
        self.assertEqual(space.candidate_from_dict(named), candidate)
        self.assertTrue(space.valid(named))
        self.assertFalse(space.valid({**named, "unused": 1}))
        self.assertEqual(space.to_spec()["candidate_format"], "named_values.v1")
        experiment = make_experiment_spec("run-x", TASK, space.to_spec(), cfg, FakeEvaluator(), "ga", 7)
        self.assertEqual(experiment["schema_version"], "1.0")
        self.assertEqual(experiment["task_fingerprint"], TASK["fingerprint"])

    def test_evaluation_record_has_units_cost_and_failure_without_partial_score(self):
        space = DesignSpace(config())
        evaluator = FakeEvaluator()
        with tempfile.TemporaryDirectory() as folder:
            artifact = pathlib.Path(folder) / "stats.txt"
            artifact.write_text("cycles fixture")
            success = make_evaluation_record({"status": "completed", "metrics": {"cycles": 10.0,
                "energy_uj": 2.0, "edp_uj_cycle": 20.0}, "wall_seconds": 1.2,
                "mapper_invocations": 3, "model_invocations": 0,
                "rows": [{"stats_path": str(artifact)}]},
                (16, 32, 64), space, "r1", "e1", evaluator)
            self.assertEqual(len(success["artifact_refs"][0]["sha256"]), 64)
        self.assertEqual(success["metric_units"]["energy_uj"], "uJ")
        self.assertEqual(success["cost"]["mapper_calls"], 3)
        self.assertEqual(success["candidate_values"]["pe_mesh"], 16)
        failed = make_evaluation_record({"status": "failed", "metrics": None,
            "error": "tool failed", "wall_seconds": 0.2, "rows": []},
            (16, 32, 64), space, "r1", "e1", evaluator)
        self.assertIsNone(failed["metrics"])
        self.assertEqual(failed["failure_category"], "tool_error")

    def test_published_json_schemas_are_valid_json_and_versioned(self):
        schemas = sorted((ROOT / "schemas").glob("*.schema.json"))
        self.assertEqual(len(schemas), 5)
        for path in schemas:
            with self.subTest(schema=path.name):
                schema = json.loads(path.read_text())
                self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
                self.assertIn("schema_version", schema["properties"])
                self.assertIn("required", schema)

    def test_deepseek_schema_and_ranges_are_enforced_without_network(self):
        class Response:
            def __init__(self, value):
                self.value = value
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return json.dumps({"id": "fake-request", "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                                   "choices": [{"message": {"content": json.dumps(self.value)}}]}).encode()
        cfg = config()
        captured = []
        def fake_open(request, **kwargs):
            captured.append(json.loads(request.data))
            return Response({"optimizer": "ga", "mutation_rate": 0.35,
                             "reason": "recent improvement", "expected_risk": "local optimum"})
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-only"}), \
             patch("rsi_demo.llm_controller.urllib.request.urlopen", fake_open):
            decision = DeepSeekSelector(cfg).decide(TASK, DesignSpace(cfg).to_spec(),
                {"objective": {"id": "edp_uj_cycle"}, "budget": {"wall_seconds": 60}}, [], [], 60, 4, 3)
        self.assertEqual(decision["optimizer"], "ga")
        self.assertEqual(decision["mutation_rate"], 0.35)
        self.assertEqual(decision["llm"]["prompt_tokens"], 12)
        payload = json.loads(captured[0]["messages"][1]["content"])
        self.assertEqual(payload["task"]["schema_version"], "1.0")
        self.assertEqual(payload["design_space"]["variables"][0]["id"], "pe_mesh")
        self.assertEqual(payload["budget"]["remaining_search_calls_at_most"], 4)
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-only"}), \
             patch("rsi_demo.llm_controller.urllib.request.urlopen", lambda *a, **k: Response({
                 "optimizer": "ga", "mutation_rate": 2, "reason": "bad", "expected_risk": "bad"})):
            with self.assertRaises(RuntimeError):
                DeepSeekSelector(cfg).decide(TASK, DesignSpace(cfg).to_spec(),
                    {"objective": {"id": "edp_uj_cycle"}, "budget": {"wall_seconds": 60}}, [], [], 60, 4, 3)

    def test_missing_api_key_never_uses_secret_or_starts_request(self):
        cfg = config()
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "key missing"):
                DeepSeekSelector(cfg)

    def test_llm_controller_uses_rule_fallback_on_provider_error(self):
        class BrokenSelector:
            def __init__(self, config):
                pass
            def decide(self, *args):
                raise RuntimeError("simulated API timeout")
        with tempfile.TemporaryDirectory() as folder, \
             patch("rsi_demo.controller.DeepSeekSelector", BrokenSelector):
            cfg = config()
            cfg["budget"]["max_architecture_evaluations"] = 5
            evaluator = FakeEvaluator()
            result = run_session(cfg, TASK, evaluator, ExperienceStore(pathlib.Path(folder)/"db"),
                                 pathlib.Path(folder)/"runs", mode="llm")
            self.assertEqual(result["status"], "completed_verified")
            self.assertEqual([d["controller"] for d in result["decisions"][:2]], ["rule", "rule"])
            self.assertEqual(result["decisions"][2]["controller"], "rule_fallback")
            self.assertEqual(result["decisions"][2]["llm_error"], "simulated API timeout")


if __name__ == "__main__":
    unittest.main()
