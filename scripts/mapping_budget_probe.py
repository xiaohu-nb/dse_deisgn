"""Repeat native Timeloop mapping searches across hardware, layers and budgets."""
import argparse
import copy
import itertools
import json
import pathlib
import random
import statistics
import sys

import yaml

from rsi_demo.common import ROOT, now, sha, write_json
from rsi_demo.evaluators import TimeloopEvaluator
from rsi_demo.space import DesignSpace
from rsi_demo.task import load_task


HARDWARE = {
    "m1": (8, 32, 32),
    "m2": (32, 64, 64),
    "m3": (32, 256, 256),
    "m4": (64, 128, 128),
    "m5": (128, 512, 1569),
}
LAYERS = (0, 13, 16)
SIZES = (2, 5, 10, 20)


def stats(values):
    if not values:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None, "cv": None}
    mean = statistics.mean(values)
    return {"n": len(values), "median": statistics.median(values), "mean": mean,
            "min": min(values), "max": max(values),
            "cv": statistics.stdev(values) / mean if len(values) > 1 and mean else None}


def analyze(manifest, rows):
    completed = [r for r in rows if r["status"] == "completed"]
    sizes = manifest["sizes"]
    hardware = manifest["hardware"]
    layer_ids = [int(i) for i in manifest["layers"]]
    groups = {}
    for hw, layer, size in itertools.product(hardware, layer_ids, sizes):
        selected = [r for r in completed if (r["hardware_id"], r["layer_index"], r["search_size"]) == (hw, layer, size)]
        groups[f"{hw}/layer{layer}/size{size}"] = {
            "edp_uj_cycle": stats([r["edp_uj_cycle"] for r in selected]),
            "wall_seconds": stats([r["wall_seconds"] for r in selected]),
            "successes": len(selected), "attempts": sum((r["hardware_id"], r["layer_index"], r["search_size"]) == (hw, layer, size) for r in rows)}
    network = {}
    for hw, size, seed, repeat in itertools.product(hardware, sizes, manifest.get("mapping_seeds", [None]), range(manifest["repeats"])):
        cases = [r for r in completed if r["hardware_id"] == hw and r["search_size"] == size and
                 r.get("mapping_seed") == seed and r["repeat"] == repeat]
        if len(cases) != len(layer_ids):
            continue
        by_layer = {r["layer_index"]: r for r in cases}
        cycles = sum(manifest["layers"][str(i)]["count"] * by_layer[i]["cycles"] for i in layer_ids)
        energy = sum(manifest["layers"][str(i)]["count"] * by_layer[i]["energy_uj"] for i in layer_ids)
        key = (f"{hw}/seed{seed}/size{size}/repeat{repeat}" if seed is not None else
               f"{hw}/size{size}/repeat{repeat}")
        network[key] = {"edp_uj_cycle": cycles * energy,
                                                       "cycles": cycles, "energy_uj": energy,
                                                       "wall_seconds": sum(r["wall_seconds"] for r in cases)}
    ranks = {}
    for size in sizes:
        values = {hw: stats([v["edp_uj_cycle"] for key, v in network.items()
                              if key.startswith(f"{hw}/") and f"/size{size}/" in key])["median"]
                  for hw in hardware}
        ranks[str(size)] = sorted(values, key=lambda hw: values[hw] if values[hw] is not None else float("inf"))
    return {"cases_completed": len(completed), "cases_total": len(rows),
            "reused_cases": sum(bool(r.get("reused_from")) for r in rows),
            "new_mapper_calls": sum(not r.get("reused_from") for r in rows), "per_layer": groups,
            "selected_layer_network": network, "median_hardware_rank": ranks}


def report(manifest, analysis):
    lines = ["# Mapping 搜索预算敏感性实验", "", f"运行时间：{manifest['created_at']}",
             f"配置：{len(manifest['hardware'])} 个硬件 × {len(manifest['layers'])} 个 ResNet50 层 × {len(manifest['sizes'])} 个 search-size × {len(manifest.get('mapping_seeds', [None]))} 个 mapper seed × {manifest['repeats']} 次重复。",
             f"完成：{analysis['cases_completed']}/{analysis['cases_total']} 个案例，其中本轮新增 {analysis['new_mapper_calls']} 次 Mapper 调用、复用 {analysis['reused_cases']} 个已测案例。",
             "", "每层数据中的 EDP 为该层 cycles × energy；跨层排名使用选中层的重复次数加权后计算 sum(cycles) × sum(energy)。这不是完整 ResNet50 分数。", "",
             "| 硬件 | 层 | size | 成功/次数 | EDP 中位数 | EDP CV | 耗时中位数 s |", "|---|---:|---:|---:|---:|---:|---:|"]
    for hw, layer, size in itertools.product(manifest["hardware"],
                                             [int(i) for i in manifest["layers"]], manifest["sizes"]):
        item = analysis["per_layer"][f"{hw}/layer{layer}/size{size}"]
        edp, wall = item["edp_uj_cycle"], item["wall_seconds"]
        number = lambda x: "NA" if x is None else f"{x:.4g}"
        lines.append(f"| {hw} | {layer} | {size} | {item['successes']}/{item['attempts']} | {number(edp['median'])} | {number(edp['cv'])} | {number(wall['median'])} |")
    lines.extend(["", "## 选中层的硬件排名（中位数 EDP，低者优先）", ""])
    for size, rank in analysis["median_hardware_rank"].items():
        lines.append(f"- search-size={size}: {' < '.join(rank)}")
    lines.extend(["", "注意：每个 workload 层使用 base seed + layer index。固定 seed 用于复现，不同 seed 用于估计随机搜索波动。排名变化提示预算敏感性，不单独证明全局最优或完整网络排名。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--hardware-ids", choices=sorted(HARDWARE), nargs="+", default=sorted(HARDWARE))
    parser.add_argument("--layer-indices", type=int, nargs="+", default=list(LAYERS))
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--mapping-seeds", type=int, nargs="+", default=[0],
                        help="Native mapper uint32 seeds for paired repeats")
    parser.add_argument("--reference-run", type=pathlib.Path,
                        help="Reuse matching saved cases, preserving their original artifact paths")
    parser.add_argument("--timeout-seconds", type=float, default=30)
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout_seconds <= 0:
        parser.error("need at least one repeat and a positive per-layer timeout")
    sizes = tuple(args.sizes)
    if not sizes or len(set(sizes)) != len(sizes) or any(type(s) is not int or s < 1 for s in sizes):
        parser.error("sizes must be distinct positive integers")
    mapping_seeds = tuple(args.mapping_seeds)
    if (not mapping_seeds or len(set(mapping_seeds)) != len(mapping_seeds) or
            any(type(s) is not int or not 0 <= s <= 0xFFFFFFFF for s in mapping_seeds)):
        parser.error("mapping seeds must be distinct uint32 values")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/demo.yaml").read_text())
    task = load_task(cfg["dosa_root"], "resnet50")
    space = DesignSpace(cfg)
    hardware = {key: HARDWARE[key] for key in args.hardware_ids}
    layer_ids = tuple(args.layer_indices)
    if not layer_ids or len(set(layer_ids)) != len(layer_ids) or any(x not in range(len(task["layers"])) for x in layer_ids):
        parser.error("layer indices must be distinct valid ResNet50 layer indices")
    for hw in hardware.values():
        if not space.valid(hw):
            raise ValueError(f"hardware outside the design space: {hw}")
    reference = args.reference_run.resolve() if args.reference_run else None
    if reference:
        source_manifest = json.loads((reference / "manifest.json").read_text())
        expected = {"workload": "resnet50", "hardware": json.loads(json.dumps(hardware)),
                    "layers": {str(i): task["layers"][i] for i in layer_ids},
                    "repeats": args.repeats, "mapping_seeds": mapping_seeds,
                    "mapper_algorithm": "random", "mapper_threads": 1,
                    "per_layer_timeout_seconds": args.timeout_seconds, "task_fingerprint": task["fingerprint"]}
        expected = json.loads(json.dumps(expected))
        if any(source_manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("reference run uses an incompatible experiment protocol")
    manifest = {"created_at": now(), "workload": "resnet50", "hardware": hardware,
                "layers": {str(i): task["layers"][i] for i in layer_ids}, "sizes": sizes,
                "repeats": args.repeats, "mapping_seeds": mapping_seeds,
                "mapper_algorithm": "random", "mapper_threads": 1,
                "per_layer_timeout_seconds": args.timeout_seconds,
                "script_sha256": sha(__file__), "task_fingerprint": task["fingerprint"],
                "reference_run": str(reference) if reference else None,
                "reference_manifest_sha256": sha(reference / "manifest.json") if reference else None}
    manifest = json.loads(json.dumps(manifest))
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if {k: v for k, v in previous.items() if k != "created_at"} != {k: v for k, v in manifest.items() if k != "created_at"}:
            raise ValueError("existing output has a different experiment manifest")
        manifest = previous
    else:
        write_json(manifest_path, manifest)
    evaluators = {}
    for size in sizes:
        item = copy.deepcopy(cfg)
        item["evaluator"]["mapping_samples"] = size
        item["evaluator"]["call_timeout_seconds"] = args.timeout_seconds
        for mapping_seed in mapping_seeds:
            seeded = copy.deepcopy(item)
            seeded["evaluator"]["mapping_seed"] = mapping_seed
            evaluators[(size, mapping_seed)] = TimeloopEvaluator(seeded)
    plan = list(itertools.product(range(args.repeats), mapping_seeds, hardware, layer_ids, sizes))
    random.Random(20261202).shuffle(plan)
    rows = []
    for repeat, mapping_seed, hw, layer, size in plan:
        case_id = f"r{repeat}-seed{mapping_seed}-{hw}-l{layer}-s{size}"
        result_path = out / "cases" / case_id / "result.json"
        if result_path.exists():
            rows.append(json.loads(result_path.read_text()))
            continue
        if reference and size in source_manifest["sizes"]:
            source_case = reference / "cases" / case_id / "result.json"
            reused = json.loads(source_case.read_text())
            if (reused["candidate"] != list(HARDWARE[hw]) or reused["layer_index"] != layer or
                    reused["search_size"] != size or reused["repeat"] != repeat or
                    reused["evaluator_protocol_hash"] != evaluators[(size, mapping_seed)].protocol_hash):
                raise ValueError(f"reference case does not match: {case_id}")
            result = {**reused, "reused_from": str(source_case)}
            write_json(result_path, result)
            rows.append(result)
            continue
        print(f"{len(rows)+1}/{len(plan)} {case_id}", flush=True)
        evaluator = evaluators[(size, mapping_seed)]
        one_layer = {"layers": [{**task["layers"][layer], "count": 1}]}
        record = evaluator.evaluate(one_layer, hardware[hw], out / "cases" / case_id / "evaluation",
                                            args.timeout_seconds + 5, experiment_id=out.name)
        metrics = record.get("metrics") or {}
        result = {"case_id": case_id, "repeat": repeat, "mapping_seed": mapping_seed, "hardware_id": hw,
                  "candidate": hardware[hw], "layer_index": layer, "layer_name": task["layers"][layer]["name"],
                  "search_size": size, "status": record["status"], "error": record.get("error"),
                  "cycles": metrics.get("cycles"), "energy_uj": metrics.get("energy_uj"),
                  "edp_uj_cycle": metrics.get("edp_uj_cycle"), "wall_seconds": record["wall_seconds"],
                  "mapper_calls": record["mapper_invocations"], "valid_summaries_observed":
                  record["rows"][0]["valid_summaries_observed"] if record.get("rows") else None,
                  "artifact_dir": record["artifact_dir"], "evaluator_protocol_hash": record["evaluator_protocol_hash"]}
        result["mapping_search"] = record["mapping_search"]
        write_json(result_path, result)
        rows.append(result)
    analysis = analyze(manifest, rows)
    write_json(out / "analysis.json", analysis)
    (out / "report.md").write_text(report(manifest, analysis), encoding="utf-8")
    print(json.dumps({"output": str(out), "completed": analysis["cases_completed"],
                      "total": analysis["cases_total"], "rank": analysis["median_hardware_rank"]}, ensure_ascii=False))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
