from __future__ import annotations

import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time

from .common import ROOT, sha, stable_hash, write_json
from .space import DesignSpace
from .specs import make_evaluation_record


class TimeloopEvaluator:
    name = "timeloop"

    def __init__(self, config):
        self.config = config
        self.design_space = DesignSpace(config)
        settings = config["evaluator"]
        if settings["name"] != "timeloop" or settings["mapper_algorithm"] != "random":
            raise ValueError("v0.1 supports the timeloop evaluator with random native mapper only")
        if settings["mapping_samples"] < 1 or settings["threads"] != 1 or settings["call_timeout_seconds"] <= 0:
            raise ValueError("positive mapping samples/timeout and one native thread are required")
        dosa = pathlib.Path(config["dosa_root"]).resolve()
        binaries = dosa / "accelergy-timeloop-infrastructure/src/timeloop/bin"
        self.mapper = binaries / "timeloop-mapper"
        self.model = binaries / "timeloop-model"
        for path in (self.mapper, self.model):
            if not path.is_file():
                raise FileNotFoundError(path)
        if not shutil.which("accelergy"):
            raise RuntimeError("activate the server's dosa conda environment before running")
        files = [self.mapper, self.model, dosa / "dataset/hw/hardware_config.py",
                 dosa / "dataset/hw/gemmini/gemmini_config.py", dosa / "dataset/hw/gemmini/arch/arch.yaml",
                 dosa / "dataset/hw/gemmini/mapspace/mapspace_real_gemmini.yaml", ROOT / "rsi_demo/worker.py"]
        self.provenance = {str(path): sha(path) for path in files}
        self.protocol = {"name": self.name, "settings": config["evaluator"], "hashes": self.provenance,
                         "python": sys.version, "conda_environment": os.environ.get("CONDA_DEFAULT_ENV"),
                         "units": "edp_uj_cycle", "aggregation": "sum(repeats*cycles)*sum(repeats*energy_uj)"}
        self.protocol_hash = stable_hash(self.protocol)

    def evaluate(self, task, candidate, directory, remaining_seconds, chosen_rows=None, experiment_id=None):
        directory = pathlib.Path(directory).resolve()
        directory.mkdir(parents=True, exist_ok=False)
        request = {"dosa_root": str(pathlib.Path(self.config["dosa_root"]).resolve()),
                   "task": task, "candidate": list(candidate), "directory": str(directory),
                   "kind": "verify" if chosen_rows is not None else "search",
                   "chosen_rows": chosen_rows, "evaluator": self.config["evaluator"],
                   "mapper_binary": str(self.mapper), "model_binary": str(self.model)}
        write_json(directory / "request.json", request)
        started = time.monotonic()
        env = os.environ.copy()
        env.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        raw = {}
        status, error = "failed", None
        with (directory / "worker.log").open("w") as log:
            proc = subprocess.Popen([sys.executable, "-m", "rsi_demo.worker", str(directory / "request.json")],
                                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=max(0.05, remaining_seconds))
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                if isinstance(exc, KeyboardInterrupt):
                    raise
                code, error = -1, "architecture evaluation exceeded remaining session time"
            finally:
                # Inner native-tool timeouts may leave accelergy children alive.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if (directory / "native_result.json").exists():
                raw = json.loads((directory / "native_result.json").read_text())
            if code == 0 and raw.get("status") == "completed":
                status = "completed"
        result = {"status": status, "metrics": raw.get("metrics") if status == "completed" else None,
                  "error": error or raw.get("error"), "mapper_invocations": raw.get("mapper_invocations", 0),
                  "model_invocations": raw.get("model_invocations", 0), "rows": raw.get("rows", []),
                  "wall_seconds": round(time.monotonic() - started, 3), "worker_returncode": code,
                  "artifact_dir": str(directory)}
        result = make_evaluation_record(result, candidate, self.design_space, directory.parent.name,
                                        experiment_id or directory.parent.name, self, chosen_rows is not None)
        write_json(directory / "evaluation.json", result)
        return result
