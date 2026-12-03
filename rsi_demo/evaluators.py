from __future__ import annotations

import copy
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
        self.config = copy.deepcopy(config)
        config = self.config
        self.design_space = DesignSpace(config)
        settings = config["evaluator"]
        if settings["name"] != "timeloop" or settings["mapper_algorithm"] != "random":
            raise ValueError("v0.1 supports the timeloop evaluator with random native mapper only")
        mapping_seed = settings.get("mapping_seed")
        if (type(settings["mapping_samples"]) is not int or settings["mapping_samples"] < 1 or
                settings["threads"] != 1 or settings["call_timeout_seconds"] <= 0 or
                (mapping_seed is not None and
                 (type(mapping_seed) is not int or not 0 <= mapping_seed <= 0xFFFFFFFF))):
            raise ValueError("positive mapping samples/timeout, one thread, and optional uint32 mapping_seed are required")
        dosa = pathlib.Path(config["dosa_root"]).resolve()
        binaries = dosa / "accelergy-timeloop-infrastructure/src/timeloop/bin"
        mapper_setting = settings.get("mapper_binary") or os.environ.get("RSI_TIMELOOP_MAPPER")
        if mapping_seed is not None and mapper_setting is None:
            mapper_setting = str(dosa / "accelergy-timeloop-infrastructure/src/timeloop-seeded/bin/timeloop-mapper")
        self.mapper = pathlib.Path(mapper_setting or binaries / "timeloop-mapper").resolve()
        self.supports_mapping_seed = bool(mapper_setting)
        if mapping_seed is not None and not self.supports_mapping_seed:
            raise RuntimeError("mapping_seed requires the seeded Timeloop mapper; set RSI_TIMELOOP_MAPPER")
        self.model = binaries / "timeloop-model"
        for path in (self.mapper, self.model):
            if not path.is_file():
                raise FileNotFoundError(path)
        if not shutil.which("accelergy"):
            raise RuntimeError("activate the server's dosa conda environment before running")
        files = [self.mapper, self.model, dosa / "dataset/hw/hardware_config.py",
                 dosa / "dataset/hw/gemmini/gemmini_config.py", dosa / "dataset/hw/gemmini/arch/arch.yaml",
                 dosa / "dataset/hw/gemmini/mapspace/mapspace_real_gemmini.yaml", ROOT / "rsi_demo/worker.py"]
        if mapper_setting:
            build_metadata = self.mapper.parent / "seed-build.json"
            if build_metadata.exists():
                files.append(build_metadata)
            shared_model = self.mapper.parent.parent / "lib/libtimeloop-model.so"
            if shared_model.exists():
                files.append(shared_model)
        self.library_paths = ([str(self.mapper.parent.parent / "lib"),
                               str(pathlib.Path.home() / ".local/timeloop-deps/usr/lib/x86_64-linux-gnu")]
                              if mapper_setting else [])
        for library_dir in self.library_paths:
            for name in ("libconfig++.so.9", "libyaml-cpp.so.0.6"):
                path = pathlib.Path(library_dir) / name
                if path.is_file():
                    files.append(path)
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
                   "mapper_binary": str(self.mapper), "model_binary": str(self.model),
                   "mapping_seed": self.config["evaluator"].get("mapping_seed")}
        write_json(directory / "request.json", request)
        started = time.monotonic()
        env = os.environ.copy()
        if self.library_paths:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(self.library_paths + [env.get("LD_LIBRARY_PATH", "")])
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
            if code == -1:
                from .worker import parse_mapper_stop
                for index, attempt in enumerate(raw.get("mapper_search", [])):
                    if attempt["search_stop_reason"] == "running":
                        log = directory / f"layer_{index:03d}/tool.log"
                        snapshot = parse_mapper_stop(log.read_text(errors="replace") if log.exists() else "",
                                                     attempt["requested_valid_mappings"], 0)
                        attempt.update(actual_valid_mappings=snapshot["actual_valid_mappings"],
                                       attempted_mappings=snapshot["attempted_mappings"],
                                       count_is_final=False, search_stop_reason="session_wall_timeout")
            if code == 0 and raw.get("status") == "completed":
                status = "completed"
        result = {"status": status, "metrics": raw.get("metrics") if status == "completed" else None,
                  "error": error or raw.get("error"), "mapper_invocations": raw.get("mapper_invocations", 0),
                  "model_invocations": raw.get("model_invocations", 0), "rows": raw.get("rows", []),
                  "mapper_search": raw.get("mapper_search", []),
                  "failure_category": raw.get("failure_category"),
                  "wall_seconds": round(time.monotonic() - started, 3), "worker_returncode": code,
                  "artifact_dir": str(directory)}
        result = make_evaluation_record(result, candidate, self.design_space, directory.parent.name,
                                        experiment_id or directory.parent.name, self, chosen_rows is not None)
        write_json(directory / "evaluation.json", result)
        return result
