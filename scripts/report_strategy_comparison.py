"""Generate plots, paired summaries and detailed audits from completed trials only."""
import argparse
import collections
import json
import math
import pathlib
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rsi_demo.common import ROOT, now, sha, write_json
from scripts.audit_rsi_runs import audit
from scripts.compare_rsi_strategies import GROUPS, BOUNDARIES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=pathlib.Path)
    args = parser.parse_args()
    root = args.directory.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    assert all(sha(ROOT / path) == value for path, value in manifest["implementation_hashes"].items())
    assert sha(ROOT / "scripts/compare_rsi_strategies.py") == manifest["driver_sha256"]
    assert all(sha(path) == value for path, value in manifest["task_source_hashes"].items())
    results = [json.loads(p.read_text()) for p in sorted(root.glob("*/result.json"))]
    if len(results) != len(manifest["jobs"]):
        raise RuntimeError("experiment is incomplete; wait for all trials before final analysis")
    details, rows = [], []
    initial_metrics, repeated_metrics = {}, {}
    for result in results:
        if result["status"] != "completed_verified":
            details.append(result)
            continue
        checked, summary = audit(result["directory"])
        protocol = summary["evaluator_protocol"]
        records = summary["evaluations"]
        events = [json.loads(s) for s in (pathlib.Path(result["directory"])/"events.jsonl").read_text().splitlines()]
        api = [e for e in events if e["type"] == "policy_call" and e.get("api_attempted")]
        assert all(r["evaluator_protocol_hash"] == summary["evaluator_hash"] for r in records)
        job = next(j for j in manifest["jobs"] if j["trial_id"] == result["trial_id"])
        assert [r["candidate"] for r in records[:8]] == job["config"]["initial_design"]
        initial = [r["metrics"] for r in records[:8]]
        if result["seed"] in initial_metrics:
            assert initial_metrics[result["seed"]] == initial
        initial_metrics[result["seed"]] = initial
        for record in records:
            key = (result["seed"], tuple(record["candidate"]))
            if key in repeated_metrics:
                assert repeated_metrics[key] == record["metrics"]
            repeated_metrics[key] = record["metrics"]
        assert len({tuple(r["candidate"]) for r in records}) == len(records)
        assert checked["state_replay_matched"]
        assert result["action_boundaries"] == sorted(set(result["action_boundaries"]))
        assert set(result["action_boundaries"]) <= set(BOUNDARIES)
        initial_best = min(r["metrics"]["edp_uj_cycle"] for r in records[:8] if r["status"] == "completed")
        mapping = [m for r in records for m in r.get("mapping_search", [])]
        assert len(mapping) == sum(r["mapper_invocations"] for r in records)
        requested = sum(m["requested_valid_mappings"] for m in mapping)
        observed = sum(m.get("actual_valid_mappings", 0) or 0 for m in mapping)
        detail = {**result, "initial_best_edp": initial_best,
                  "improvement_over_initial": initial_best/result["best_edp_uj_cycle"],
                  "api_successes": sum(e["status"] == "ok" for e in api), "api_attempts": len(api),
                  "api_statuses": dict(collections.Counter(e["status"] for e in api)),
                  "policy_fallbacks": sum(e["type"] == "policy_fallback" for e in events),
                  "mapping_requested_valid": requested, "mapping_observed_valid": observed,
                  "mapping_counts_complete": all(m.get("count_is_final") for m in mapping),
                  "mapping_wall_seconds": sum(m.get("mapper_wall_seconds", 0) or 0 for m in mapping),
                  "total_verification_calls": summary["budget_ledger"]["stage_spent"]["verify"],
                  "verification_relative_error": summary["verification"]["relative_error"],
                  "summary_sha256": sha(pathlib.Path(result["directory"])/"summary.json"),
                  "action_details": [{"at": a["candidate_evaluations_at_action"], "action": a["action"]["action"],
                                      "payload": a["action"]["payload"], "reason": a["action"]["reason"]}
                                     for a in summary["rsi_actions"]]}
        details.append(detail)
        rows.append(detail)
    # Every seed block must use identical measured initialization scores, not only identical candidates.
    seeds = sorted({j["seed"] for j in manifest["jobs"]})
    paired = {}
    for seed in seeds:
        selected = [r for r in rows if r["seed"] == seed]
        best = min(r["best_edp_uj_cycle"] for r in selected) if selected else None
        initial = {r["initial_best_edp"] for r in selected}
        assert len(initial) <= 1
        ordered = sorted(selected, key=lambda r: r["best_edp_uj_cycle"])
        ranks, rank_values = [], []
        for row in ordered:
            score = row["best_edp_uj_cycle"]
            if not rank_values or not math.isclose(score, rank_values[-1], rel_tol=1e-12, abs_tol=0.0):
                ranks.append([row["group"]])
                rank_values.append(score)
            else:
                ranks[-1].append(row["group"])
        paired[str(seed)] = {"best_observed_across_methods": best,
                             "ranking": ranks,
                             "ratios_to_batch_best": {r["group"]: r["best_edp_uj_cycle"]/best for r in selected}}
    aggregate = {}
    for group in GROUPS:
        selected = [r for r in rows if r["group"] == group]
        scores = [r["best_edp_uj_cycle"] for r in selected]
        aggregate[group] = {"verified": len(selected), "median_edp": statistics.median(scores) if scores else None,
                            "min_edp": min(scores) if scores else None, "max_edp": max(scores) if scores else None,
                            "mean_edp": statistics.mean(scores) if scores else None,
                            "sample_std_edp": statistics.stdev(scores) if len(scores)>1 else None,
                            "median_search_attempts": statistics.median(r["search_attempts"] for r in selected) if selected else None,
                            "median_wall_seconds": statistics.median(r["wall_seconds"] for r in selected) if selected else None,
                            "total_api_calls": sum(r["api_attempts"] for r in selected),
                            "total_api_successes": sum(r["api_successes"] for r in selected),
                            "total_prompt_tokens": sum(r["rsi_cost"]["prompt_tokens"] for r in selected),
                            "total_completion_tokens": sum(r["rsi_cost"]["completion_tokens"] for r in selected)}
    write_json(root / "final-analysis.json", {"at": now(), "results": details, "paired": paired, "aggregate": aggregate,
                "audit": {"implementation_hashes_match": True, "task_hashes_match": True,
                          "paired_initial_metrics_match": True, "repeated_candidate_metrics_match": True,
                          "unique_seed_candidate_pairs": len(repeated_metrics)}, "report_script_sha256": sha(__file__)})
    lines = ["# 六组策略正式比较结果", "", "50 个搜索尝试预算（含共同初始化 8 点），另 1 次最佳 mapping 复核；ResNet50 全部唯一层，Mapping size=100。",
             "", "| 组 | 方法 | seed 0 EDP | seed 1 EDP | seed 2 EDP | 中位数 EDP | 中位搜索次数 | 中位总耗时 s |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda x: "NA" if x is None else f"{x:.5g}"
    for group, name in GROUPS.items():
        scores = [next((r["best_edp_uj_cycle"] for r in rows if r["group"]==group and r["seed"]==seed), None) for seed in seeds]
        item = aggregate[group]
        lines.append(f"| {group} | {name} | " + " | ".join(fmt(x) for x in scores) +
                     f" | {fmt(item['median_edp'])} | {fmt(item['median_search_attempts'])} | {fmt(item['median_wall_seconds'])} |")
    lines += ["", "EDP 单位为 uJ·cycle，越小越好。seed 同时控制配对初始化/外层提案与预注册的内层 Mapping seed 块。",
              "", "## 成本与协议审计", "",
              "| 试验 | 搜索次数 | 成功硬件 | 100 mapping 达标/实际层调用 | API 成功/调用 | 动作 |",
              "|---|---:|---:|---:|---:|---|"]
    for row in rows:
        lines.append(f"| {row['trial_id']} | {row['search_attempts']} | {row['search_successes']} | "
                     f"{row['mapping_target_reached']}/{row['mapping_calls']} | {row['api_successes']}/{row['api_attempts']} | "
                     f"{dict(collections.Counter(row['actions']))} |")
    lines += ["", "## 每个 seed 的最终排名", ""]
    for seed, value in paired.items():
        lines.append(f"- seed {seed}: " + " < ".join("=".join(tie) for tie in value["ranking"]))
    lines += ["", "## 解释边界", "",
              "这是本次固定任务和预算的配对实验，只有三个 seed。最优值是当前 Mapping 预算下已测最佳，不是全空间最优。",
              "若 API 失败或动作被拒绝，最终策略包含已记录的 continue/规则回退，不能把它当作纯 LLM 无故障结果。",
              "固定 Mapping size=100 仍可能因无效映射限制等提前停止；实际达标比例已列出，不能据此声称所有候选均获得 100 个有效 mapping。",
              "RSI 若提前切阶段或停止，会留下未使用搜索名额。图中提前结束后延续其最终 best 值仅用于展示预算上限下的结果，实际用量以表格为准。",
              "各试验在不同 CPU 上并发、线程数受限；共享服务器负载仍影响墙钟，不能把小幅时间差完全归因于策略。",
              "GA/BO 是当前共享历史的简化实现，D/E/F 只能沿预声明阶段前进；这轮不能推断任意算法集合或跨任务泛化。"]
    (root / "final-report.md").write_text("\n".join(lines), encoding="utf-8")
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for index, (group, name) in enumerate(GROUPS.items()):
        selected = [r for r in rows if r["group"] == group]
        if not selected:
            continue
        curves = []
        for row in selected:
            curve = row["best_so_far"]
            reference = paired[str(row["seed"])]["best_observed_across_methods"]
            if not curve or any(v is None for v in curve):
                continue
            padded = curve + [curve[-1]] * (50-len(curve))
            curves.append(np.array(padded)/reference)
        if curves:
            curves = np.array(curves)
            axes[0].plot(range(1,51), np.median(curves, axis=0), label=f"{group}: {name}", color=colors[index])
            axes[0].fill_between(range(1,51), np.min(curves,axis=0), np.max(curves,axis=0), color=colors[index],alpha=.08)
        axes[1].scatter([index]*len(selected), [r["best_edp_uj_cycle"] for r in selected],color=colors[index],s=45)
        axes[1].plot([index-.18,index+.18],[aggregate[group]["median_edp"]]*2,color=colors[index],lw=2)
    axes[0].axvline(8, color="grey",ls="--",lw=1)
    axes[0].set(xlabel="Hardware search attempt (initial 8 included)", ylabel="Best EDP / paired batch-best EDP",yscale="log",
                title="Median best-so-far; shading = seed range")
    axes[0].legend(fontsize=8)
    axes[1].set(xticks=range(6),xticklabels=list(GROUPS),xlabel="Group",ylabel="Final measured EDP (uJ × cycle)",yscale="log",
                title="Individual paired seeds; line = median")
    for axis in axes:
        axis.grid(True,alpha=.25)
    fig.savefig(root/"strategy-comparison.png",dpi=180)
    plt.close(fig)
    print(json.dumps({"results":len(results), "verified":len(rows), "aggregate":aggregate},indent=2))


if __name__ == "__main__":
    main()
