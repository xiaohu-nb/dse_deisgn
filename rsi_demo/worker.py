"""Isolated bridge to DOSA hardware YAML generation and native Timeloop tools."""
from __future__ import annotations

import json
import math
import pathlib
import re
import subprocess
import sys
import time

import yaml

from .common import write_json


def parse_stats(path):
    text = pathlib.Path(path).read_text(errors="replace")
    cycles = re.findall(r"^Cycles:\s*([0-9.eE+\-]+)\s*$", text, re.M)
    energy = re.findall(r"^Energy:\s*([0-9.eE+\-]+)\s+uJ\s*$", text, re.M)
    if not cycles or not energy:
        raise ValueError(f"missing Cycles/Energy uJ in {path}")
    c, e = float(cycles[-1]), float(energy[-1])
    if not all(math.isfinite(x) and x > 0 for x in (c, e)):
        raise ValueError("non-positive or non-finite Timeloop metrics")
    return {"cycles": c, "energy_uj": e}


def main(request_path):
    request = json.loads(pathlib.Path(request_path).read_text())
    sys.path.insert(0, request["dosa_root"])
    from dataset.hw import init_hw_config
    root = pathlib.Path(request["directory"]).resolve()
    arch = init_hw_config("gemmini", request["candidate"], root / "hardware")
    protocol = request["evaluator"]
    result = {"status": "failed", "mapper_invocations": 0, "model_invocations": 0,
              "rows": [], "error": None, "metrics": None}
    output_path = root / "native_result.json"
    write_json(output_path, result)
    started = time.monotonic()
    try:
        for i, layer in enumerate(request["task"]["layers"]):
            directory = root / f"layer_{i:03d}"
            directory.mkdir()
            if request["kind"] == "verify":
                chosen = request["chosen_rows"][i]
                mapping_path = pathlib.Path(chosen["mapping_path"])
                command = [request["model_binary"], str(arch.arch_path), str(mapping_path), layer["path"]]
                stats_path = directory / "timeloop-model.stats.txt"
                result["model_invocations"] += 1
            else:
                mapspace = yaml.safe_load(pathlib.Path(arch.BASE_MAPSPACE_PATH).read_text())
                mapspace["mapper"].update({"algorithm": protocol["mapper_algorithm"],
                    "optimization-metrics": ["edp"], "num-threads": protocol["threads"],
                    "search-size": protocol["mapping_samples"], "timeout": 1000,
                    "victory-condition": 0, "sync-interval": 0, "log-suboptimal": True})
                pe = request["candidate"][0]
                for entry in mapspace["mapspace_constraints"]:
                    if entry.get("type") == "spatial" and entry["target"] == "Accumulator":
                        entry["factors"] = f"R=1 S=1 P=1 Q=1 C<={pe} K=1 N=1"
                    elif entry.get("type") == "spatial" and entry["target"] == "Scratchpad":
                        entry["factors"] = f"R=1 S=1 P=1 Q=1 N=1 C=1 K<={pe}"
                mapping_path = directory / "mapspace.yaml"
                mapping_path.write_text(yaml.safe_dump(mapspace, sort_keys=False))
                command = [request["mapper_binary"], str(arch.arch_path), str(mapping_path), layer["path"]]
                stats_path = directory / "timeloop-mapper.stats.txt"
                result["mapper_invocations"] += 1
            write_json(output_path, result)
            print(json.dumps({"layer": layer["name"], "command": command}), flush=True)
            with (directory / "tool.log").open("w") as log:
                proc = subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=protocol["call_timeout_seconds"])
            if proc.returncode:
                raise RuntimeError(f"{layer['name']}: Timeloop exit {proc.returncode}; see {directory / 'tool.log'}")
            metrics = parse_stats(stats_path)
            summary_text = (directory / "tool.log").read_text(errors="replace")
            result["rows"].append({"layer": layer["name"], "count": layer["count"], **metrics,
                "stats_path": str(stats_path), "mapping_path": (str(directory / "timeloop-mapper.map.yaml")
                    if request["kind"] != "verify" else str(mapping_path)),
                "valid_summaries_observed": summary_text.count("=== Summary ===")})
            write_json(output_path, result)
        c = sum(row["cycles"] * row["count"] for row in result["rows"])
        e = sum(row["energy_uj"] * row["count"] for row in result["rows"])
        result.update(status="completed", metrics={"cycles": c, "energy_uj": e, "edp_uj_cycle": c * e})
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["wall_seconds"] = round(time.monotonic() - started, 3)
    write_json(output_path, result)
    print(json.dumps(result), flush=True)
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
