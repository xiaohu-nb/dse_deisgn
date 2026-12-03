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


def parse_mapper_stop(log_text, requested, mapper_wall_seconds):
    counts = re.findall(r"RSI_SEARCH_COUNTS total=(\d+) valid=(\d+)", log_text)
    match = re.search(r"STATEMENT:\s*(\d+) valid mappings found, terminating search", log_text)
    if match:
        actual = int(match.group(1))
        reason = "search_size_reached" if actual >= requested else "search_size_stop_reported"
    elif "suboptimal mappings found since the last upgrade" in log_text.lower():
        actual, reason = None, "victory_condition"
    elif "invalid mappings (" in log_text.lower() and "terminating search" in log_text.lower():
        actual, reason = None, "invalid_mapping_limit"
    elif "search algorithm is done" in log_text.lower():
        actual, reason = None, "search_exhausted"
    elif "global termination flag activated" in log_text.lower():
        actual, reason = None, "global_termination"
    else:
        actual, reason = None, "mapper_completed_without_recognized_limit"
    if counts:
        actual = int(counts[-1][1])
    return {"requested_valid_mappings": requested, "actual_valid_mappings": actual,
            "attempted_mappings": int(counts[-1][0]) if counts else None,
            "count_is_final": reason != "mapper_completed_without_recognized_limit",
            "search_stop_reason": reason, "mapper_wall_seconds": round(mapper_wall_seconds, 6)}


def parse_valid_mappings(log_text):
    counts = re.findall(r"RSI_SEARCH_COUNTS total=(\d+) valid=(\d+)", log_text)
    if counts:
        return int(counts[-1][1])
    matches = re.findall(r"STATEMENT:\s*(\d+) valid mappings found, terminating search", log_text)
    return int(matches[-1]) if matches else None


def main(request_path):
    request = json.loads(pathlib.Path(request_path).read_text())
    sys.path.insert(0, request["dosa_root"])
    from dataset.hw import init_hw_config
    root = pathlib.Path(request["directory"]).resolve()
    arch = init_hw_config("gemmini", request["candidate"], root / "hardware")
    protocol = request["evaluator"]
    result = {"status": "failed", "mapper_invocations": 0, "model_invocations": 0,
              "rows": [], "mapper_search": [], "error": None, "metrics": None}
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
                base_seed = request.get("mapping_seed")
                mapper_seed = (int(base_seed) + i) & 0xFFFFFFFF if base_seed is not None else None
                mapspace = yaml.safe_load(pathlib.Path(arch.BASE_MAPSPACE_PATH).read_text())
                mapspace["mapper"].update({"algorithm": protocol["mapper_algorithm"],
                    "optimization-metrics": ["edp"], "num-threads": protocol["threads"],
                    "search-size": protocol["mapping_samples"], "timeout": 1000,
                    "victory-condition": 0, "sync-interval": 0, "log-suboptimal": True})
                if mapper_seed is not None:
                    mapspace["mapper"]["random-seed"] = mapper_seed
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
                search_attempt = {"layer": layer["name"], "mapper_seed": mapper_seed,
                                  "requested_valid_mappings": protocol["mapping_samples"],
                                  "actual_valid_mappings": None, "search_stop_reason": "running",
                                  "mapper_wall_seconds": None}
                result["mapper_search"].append(search_attempt)
            write_json(output_path, result)
            print(json.dumps({"layer": layer["name"], "command": command}), flush=True)
            mapper_started = time.monotonic()
            try:
                with (directory / "tool.log").open("w") as log:
                    proc = subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                                          timeout=protocol["call_timeout_seconds"])
            except subprocess.TimeoutExpired:
                mapper_wall = time.monotonic() - mapper_started
                if request["kind"] != "verify":
                    partial_log = (directory / "tool.log").read_text(errors="replace")
                    search_attempt.update(actual_valid_mappings=parse_valid_mappings(partial_log),
                                          search_stop_reason="wall_timeout",
                                          count_is_final=False,
                                          mapper_wall_seconds=round(mapper_wall, 6))
                    write_json(output_path, result)
                raise
            mapper_wall = time.monotonic() - mapper_started
            if request["kind"] != "verify":
                summary_text = (directory / "tool.log").read_text(errors="replace")
                search_attempt.update(parse_mapper_stop(summary_text, protocol["mapping_samples"], mapper_wall))
                if mapper_seed is not None:
                    acknowledged = re.findall(r"RSI_RANDOM_SEED (\d+)", summary_text)
                    search_attempt["seed_acknowledged"] = acknowledged == [str(mapper_seed)]
                    if not search_attempt["seed_acknowledged"]:
                        raise RuntimeError("Mapper did not acknowledge the requested random seed")
            if proc.returncode:
                if request["kind"] != "verify":
                    search_attempt.update(search_stop_reason="tool_error", count_is_final=False)
                raise RuntimeError(f"{layer['name']}: Timeloop exit {proc.returncode}; see {directory / 'tool.log'}")
            metrics = parse_stats(stats_path)
            if request["kind"] == "verify":
                summary_text = (directory / "tool.log").read_text(errors="replace")
            row = {"layer": layer["name"], "count": layer["count"], **metrics,
                "stats_path": str(stats_path), "mapping_path": (str(directory / "timeloop-mapper.map.yaml")
                    if request["kind"] != "verify" else str(mapping_path)),
                "valid_summaries_observed": summary_text.count("=== Summary ===")}
            if request["kind"] != "verify":
                search_metadata = dict(search_attempt)
                search_attempt.update(search_metadata)
                row.update({k: v for k, v in search_metadata.items() if k != "layer"})
            else:
                row["mapper_wall_seconds"] = round(mapper_wall, 6)
            result["rows"].append(row)
            write_json(output_path, result)
        c = sum(row["cycles"] * row["count"] for row in result["rows"])
        e = sum(row["energy_uj"] * row["count"] for row in result["rows"])
        result.update(status="completed", metrics={"cycles": c, "energy_uj": e, "edp_uj_cycle": c * e})
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["failure_category"] = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "tool_error"
    result["wall_seconds"] = round(time.monotonic() - started, 3)
    write_json(output_path, result)
    print(json.dumps(result), flush=True)
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
