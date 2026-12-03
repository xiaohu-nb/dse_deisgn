import contextlib
import io
import json
import pathlib
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

import yaml

from rsi_demo.worker import main, parse_mapper_stop


class MapperProtocolTests(unittest.TestCase):
    def test_early_stop_retains_actual_count(self):
        text = ("RSI_SEARCH_COUNTS total=1020 valid=17\n"
                "[0] STATEMENT: 1000 invalid mappings (0 fanout, 1000 capacity) found since the last valid mapping, terminating search.")
        result = parse_mapper_stop(text, 100, 2)
        self.assertEqual(result["actual_valid_mappings"], 17)
        self.assertEqual(result["attempted_mappings"], 1020)
        self.assertEqual(result["search_stop_reason"], "invalid_mapping_limit")
        self.assertTrue(result["count_is_final"])

    def test_worker_acknowledgement_and_timeout_preserve_cost(self):
        for mode in ("success", "timeout", "ignored_seed"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                root = pathlib.Path(temp)
                base = root / "base.yaml"
                base.write_text(yaml.safe_dump({"mapper": {}, "mapspace_constraints": []}))
                hw = types.ModuleType("dataset.hw")
                hw.init_hw_config = lambda *args: types.SimpleNamespace(arch_path="test.yaml", BASE_MAPSPACE_PATH=base)
                request = {"dosa_root": temp, "directory": temp, "candidate": [32, 64, 64],
                           "kind": "search", "mapper_binary": "test-only", "mapping_seed": 7,
                           "evaluator": {"mapper_algorithm": "random", "threads": 1,
                                         "mapping_samples": 20, "call_timeout_seconds": 1},
                           "task": {"layers": [{"name": "a", "path": "a.yaml", "count": 1}]}}
                req = root / "request.json"
                req.write_text(json.dumps(request))

                def native(command, cwd, stdout, **kwargs):
                    config = yaml.safe_load((cwd / "mapspace.yaml").read_text())
                    self.assertEqual(config["mapper"]["random-seed"], 7)
                    stdout.write("RSI_SEARCH_COUNTS total=50 valid=3\n")
                    stdout.flush()
                    if mode == "timeout":
                        raise subprocess.TimeoutExpired(command, 1)
                    if mode != "ignored_seed":
                        stdout.write("RSI_RANDOM_SEED 7\n")
                    stdout.write("RSI_SEARCH_COUNTS total=90 valid=20\n"
                                 "[0] STATEMENT: 20 valid mappings found, terminating search.\n")
                    stdout.flush()
                    (cwd / "timeloop-mapper.stats.txt").write_text("Cycles: 100\nEnergy: 2 uJ\n")
                    return types.SimpleNamespace(returncode=0)

                with patch.dict("sys.modules", {"dataset.hw": hw}), patch("rsi_demo.worker.subprocess.run", native), contextlib.redirect_stdout(io.StringIO()):
                    code = main(req)
                result = json.loads((root / "native_result.json").read_text())
                search = result["mapper_search"][0]
                self.assertEqual(result["mapper_invocations"], 1)
                if mode == "success":
                    self.assertEqual(code, 0)
                    self.assertEqual(search["actual_valid_mappings"], 20)
                    self.assertTrue(search["seed_acknowledged"])
                elif mode == "timeout":
                    self.assertEqual(code, 2)
                    self.assertEqual(search["actual_valid_mappings"], 3)
                    self.assertFalse(search["count_is_final"])
                    self.assertEqual(result["failure_category"], "timeout")
                else:
                    self.assertEqual(code, 2)
                    self.assertFalse(search["seed_acknowledged"])
                    self.assertIsNone(result["metrics"])
