"""Frozen paired six-strategy experiment; each trial owns its evaluator and store."""
import argparse
import concurrent.futures
import contextlib
import copy
import itertools
import json
import math
import os
import pathlib
import random
import statistics
import time
import traceback

import yaml

from rsi_demo.common import ROOT, now, sha, stable_hash, write_json
from rsi_demo.controller import run_session
from rsi_demo.evaluators import TimeloopEvaluator
from rsi_demo.memory import ExperienceStore
from rsi_demo.space import DesignSpace
from rsi_demo.task import load_task
from scripts.audit_rsi_runs import audit


GROUPS = {"A": "Random", "B": "GA", "C": "BO", "D": "GA_then_BO",
          "E": "Rule_RSI", "F": "DeepSeek_RSI"}
BOUNDARIES = [13, 18, 23, 28, 33, 38, 43, 48]


def coverage_design(space, seed, count=8):
    """Farthest-point design in normalized log coordinates, with seeded tie breaks."""
    pool = list(space.candidates)
    random.Random(seed).shuffle(pool)
    chosen = [pool.pop()]
    while len(chosen) < count:
        centers = [space.encode(c) for c in chosen]
        def distance(candidate):
            point = space.encode(candidate)
            return min(sum((a-b)**2 for a, b in zip(point, center)) for center in centers)
        index = max(range(len(pool)), key=lambda i: distance(pool[i]))
        chosen.append(pool.pop(index))
    return [list(c) for c in chosen]


def trial_config(base, group, seed, mapping_seed):
    cfg = copy.deepcopy(base)
    cfg["evaluator"].update(mapping_samples=100, mapping_seed=mapping_seed, call_timeout_seconds=30)
    cfg["budget"].update(max_architecture_evaluations=51, verification_reserve=1, wall_seconds=7200)
    cfg["initial_design"] = coverage_design(DesignSpace(cfg), seed)
    cfg["optimizer_seeds"] = {"random": seed+11, "ga": seed+101, "bo": seed+1001}
    cfg["decision_schedule"] = list(BOUNDARIES)
    cfg["rsi_controller"].update(decision_interval=5, stagnation_window=5, cooldown_evaluations=5,
                                  max_control_actions_per_boundary=1)
    cfg["llm"].update(max_api_calls=8, timeout_seconds=20, max_tokens=384)
    stages = [{"stage_id": "initialization", "optimizer": "random", "candidate_evaluations": 8}]
    for method, count in ({"A": [("random", 42)], "B": [("ga", 42)], "C": [("bo", 42)]}.get(
            group, [("ga", 21), ("bo", 21)])):
        parameters = {"mutation_rate": 0.4} if method == "ga" else {"acquisition_beta": 1.5} if method == "bo" else {}
        stages.append({"stage_id": method, "optimizer": method, "parameters": parameters, "candidate_evaluations": count})
    mode = "rsi-rule" if group == "E" else "rsi-llm" if group == "F" else "rsi-fixed"
    return cfg, {"schema_version": "1.0", "stages": stages}, mode


def run_trial(root_string, job, cpu=None):
    root = pathlib.Path(root_string)
    trial = root / job["trial_id"]
    trial.mkdir(exist_ok=True)
    if cpu is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    terminal = trial / "result.json"
    if terminal.exists():
        return json.loads(terminal.read_text())
    previous = list((trial / "runs").glob("*/summary.json"))
    if previous:
        # Never silently repeat partially spent trials under the same experimental identity.
        raise RuntimeError(f"trial has previous unindexed run; inspect {previous[0]}")
    cfg, template, mode = job["config"], job["template"], job["mode"]
    try:
        if job["group"] == "F" and not os.environ.get(cfg["llm"]["api_key_env"]):
            key_path = pathlib.Path.home() / ".config/rsi-demo/deepseek.key"
            os.environ[cfg["llm"]["api_key_env"]] = key_path.read_text().strip()
        with (trial / "run.log").open("w", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            evaluator = TimeloopEvaluator(cfg)
            if evaluator.protocol_hash != job["evaluator_protocol_hash"]:
                raise RuntimeError("evaluator protocol changed after preregistration")
            task = load_task(cfg["dosa_root"], job["workload"])
            store = ExperienceStore(trial / "experience.sqlite")
            summary = run_session(cfg, task, evaluator, store, trial / "runs", mode=mode, seed=job["seed"],
                                  workflow_template=template)
            checks, _ = audit(summary["directory"])
            assert checks["state_replay_matched"]
            assert [r["candidate"] for r in summary["evaluations"][:8]] == cfg["initial_design"]
            assert len(summary["evaluations"]) <= 50
            assert len({tuple(r["candidate"]) for r in summary["evaluations"]}) == len(summary["evaluations"])
            assert all(r["evaluator_protocol_hash"] == job["evaluator_protocol_hash"] for r in summary["evaluations"])
            mapping = [m for r in summary["evaluations"] for m in r.get("mapping_search", [])]
            assert all(m.get("seed_acknowledged") for m in mapping)
            good = [r for r in summary["evaluations"] if r["status"] == "completed"]
            policy_events = [json.loads(s) for s in (pathlib.Path(summary["directory"])/"events.jsonl").read_text().splitlines()]
            proposed = [e for e in policy_events if e["type"] == "action_proposed"]
            assert all(e["context"]["workflow_state"]["candidate_evaluations"] in BOUNDARIES for e in proposed)
            best_curve = []
            best = None
            for r in summary["evaluations"]:
                if r["status"] == "completed":
                    best = min(best, r["metrics"]["edp_uj_cycle"]) if best is not None else r["metrics"]["edp_uj_cycle"]
                best_curve.append(best)
            result = {"trial_id": job["trial_id"], "group": job["group"], "seed": job["seed"],
                      "mapping_seed": job["mapping_seed"], "status": summary["status"],
                      "directory": summary["directory"], "search_attempts": len(summary["evaluations"]),
                      "search_successes": len(good), "best_edp_uj_cycle": best_curve[-1] if best_curve else None,
                      "best_candidate": summary["best"]["candidate"] if summary["best"] else None,
                      "best_so_far": best_curve, "wall_seconds": summary["wall_seconds"],
                      "budget_ledger": summary["budget_ledger"], "rsi_cost": summary["rsi_cost"],
                      "actions": [a["action"]["action"] for a in summary["rsi_actions"]],
                      "action_boundaries": [e["context"]["workflow_state"]["candidate_evaluations"] for e in proposed],
                      "mapping_calls": len(mapping), "mapping_target_reached": sum(m.get("actual_valid_mappings") == 100 for m in mapping),
                      "mapping_stop_reasons": {key: sum(m["search_stop_reason"] == key for m in mapping)
                                               for key in sorted({m["search_stop_reason"] for m in mapping})},
                      "replay_audit": checks}
    except Exception as exc:
        result = {"trial_id": job["trial_id"], "group": job["group"], "seed": job["seed"],
                  "status": "runner_failed", "error_type": type(exc).__name__}
        (trial / "runner-error.log").write_text(traceback.format_exc())
    write_json(terminal, result)
    return result


def summarize(root, results):
    groups = {}
    lines = ["# RSI 策略比较", "", "配置：ResNet50，8 个共同覆盖式初始化点 + 最多 42 次搜索；Mapping size 100。",
             "每组 50 个搜索尝试预算，另保留 1 次最佳 mapping 重放；失败和提前停止如实计入。",
             "", "| 组 | 方法 | 完成/计划 | 已完成组 EDP 中位数 | 已完成组时间中位数 s |",
             "|---|---|---:|---:|---:|"]
    for group, name in GROUPS.items():
        selected = [r for r in results if r["group"] == group]
        good = [r for r in selected if r["status"] == "completed_verified"]
        groups[group] = {"method": name, "trials": len(selected), "verified": len(good),
                         "median_edp": statistics.median(r["best_edp_uj_cycle"] for r in good) if good else None,
                         "median_wall_seconds": statistics.median(r["wall_seconds"] for r in good) if good else None}
        item = groups[group]
        lines.append(f"| {group} | {name} | {len(good)}/{len(selected)} | {item['median_edp']} | {item['median_wall_seconds']} |")
    lines.extend(["", "结果仅使用当前固定 Mapping 预算得到的已测最佳值，非全局最优。统计样本为三个配对 seed；不声称统计显著。",
                  "每个 seed 的各方法采用相同 Mapping seed 和初始化序列；三个 seed 间同时改变外层及 Mapping seed，因此种子差异反映两者的联合变化。",
                  "硬件规模、Mapping 预算、LLM 调用数、提前停止与失败的实际成本见 results.json。此比较没有使用跨任务经验检索。"])
    write_json(root / "results.json", {"updated_at": now(), "results": results, "groups": groups})
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        parser.error("workers must be positive and seeds must be unique nonnegative integers")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load((ROOT / "configs/demo.yaml").read_text())
    jobs = []
    task = load_task(base["dosa_root"], "resnet50")
    for seed, group in itertools.product(args.seeds, GROUPS):
        cfg, template, mode = trial_config(base, group, seed, 1000+seed)
        evaluator = TimeloopEvaluator(cfg)
        jobs.append({"trial_id": f"{group}-seed{seed}", "group": group, "seed": seed, "mapping_seed": 1000+seed,
                     "workload": "resnet50", "config": cfg, "template": template, "mode": mode,
                     "evaluator_protocol_hash": evaluator.protocol_hash})
    available_cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    metadata = {"experiment": "rsi-six-strategy-comparison.v1", "created_at": now(), "workers": args.workers,
                "search_budget": 50, "verification_budget": 1, "mapping_search_size": 100,
                "initialization": "seeded maximin in normalized log coordinates; 8 shared points",
                "decision_boundaries": BOUNDARIES, "jobs": jobs,
                "task_fingerprint": task["fingerprint"], "task_source_hashes": task["source_hashes"],
                "implementation_hashes": {str(p.relative_to(ROOT)): sha(p) for p in
                                           sorted((ROOT/"rsi_demo").glob("*.py"))},
                "driver_sha256": sha(__file__), "cpu_affinity": available_cpus[:args.workers]}
    manifest_file = root / "manifest.json"
    if manifest_file.exists():
        saved = json.loads(manifest_file.read_text())
        if {k: v for k, v in saved.items() if k != "created_at"} != {k: v for k, v in metadata.items() if k != "created_at"}:
            raise ValueError("experiment drift; use a new output directory")
    else:
        write_json(manifest_file, metadata)
    for job in jobs:
        write_json(root / job["trial_id"] / "preregistered.json", job)
    if args.prepare_only:
        print(json.dumps({"prepared": str(root), "trials": len(jobs)}))
        return
    random.Random(20261203).shuffle(jobs)
    results = []
    write_json(root / "status.json", {"status": "running", "started_at": now(), "completed": 0, "total": len(jobs)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(run_trial, str(root), job,
                               available_cpus[index % min(args.workers, len(available_cpus))] if available_cpus else None): job
                   for index, job in enumerate(jobs)}
        for future in concurrent.futures.as_completed(pending):
            job = pending[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"trial_id": job["trial_id"], "group": job["group"], "seed": job["seed"],
                          "status": "runner_failed", "error_type": type(exc).__name__}
            results.append(result)
            results.sort(key=lambda r: (r["group"], r["seed"]))
            summarize(root, results)
            write_json(root / "status.json", {"status": "running", "completed": len(results), "total": len(jobs)})
            print(json.dumps(result), flush=True)
    status = "completed" if all(r["status"] == "completed_verified" for r in results) else "completed_with_failures"
    write_json(root / "status.json", {"status": status, "completed": len(results), "total": len(jobs), "finished_at": now()})


if __name__ == "__main__":
    main()
