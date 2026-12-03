"""Audit saved seeded native experiments and test a real timeout path."""
import argparse
import copy
import itertools
import json
import pathlib
import statistics

import yaml

from rsi_demo.common import ROOT, sha, write_json
from rsi_demo.evaluators import TimeloopEvaluator
from rsi_demo.task import load_task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=pathlib.Path)
    args = parser.parse_args()
    root = args.run_directory.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    results = [json.loads(p.read_text()) for p in sorted((root / "cases").glob("*/result.json"))]
    groups, summary = {}, {"same_seed_reproducible": True, "per_layer": {}}
    for result in results:
        evaluation = json.loads((pathlib.Path(result["artifact_dir"]) / "evaluation.json").read_text())
        if evaluation["status"] != "completed":
            raise AssertionError("acceptance search did not complete")
        search = evaluation["mapping_search"][0]
        assert search["seed_acknowledged"]
        assert search["mapper_seed"] == result["mapping_seed"]
        assert search["actual_valid_mappings"] == result["search_size"]
        assert search["search_stop_reason"] == "search_size_reached"
        assert evaluation["cost"]["mapping_search"]["counts_complete"]
        mapping = evaluation["rows"][0]["mapping_path"]
        key = (result["hardware_id"], result["layer_index"], result["mapping_seed"], result["search_size"])
        groups.setdefault(key, []).append((evaluation["metrics"], sha(mapping)))
    for key, samples in groups.items():
        assert len(samples) == manifest["repeats"]
        assert all(sample == samples[0] for sample in samples), key
    for hw, layer, size in itertools.product(manifest["hardware"], manifest["layers"], manifest["sizes"]):
        scores = [groups[(hw, int(layer), seed, size)][0][0]["edp_uj_cycle"]
                  for seed in manifest["mapping_seeds"]]
        summary["per_layer"][f"{hw}/layer{layer}/size{size}"] = {
            "seeds": manifest["mapping_seeds"], "edp_by_seed": scores,
            "distinct_edp": len(set(scores)), "sample_cv": statistics.stdev(scores) / statistics.mean(scores)}
    assert all(x["distinct_edp"] > 1 for x in summary["per_layer"].values())
    timeout_dir = root / "timeout-check"
    timeout_result = timeout_dir / "evaluation.json"
    if not timeout_result.exists():
        cfg = yaml.safe_load((ROOT / "configs/demo.yaml").read_text())
        cfg["evaluator"].update(mapping_seed=7, mapping_samples=100, call_timeout_seconds=0.001)
        evaluator = TimeloopEvaluator(cfg)
        task = load_task(cfg["dosa_root"], "resnet50")
        task = copy.deepcopy(task)
        task["layers"] = [{**task["layers"][0], "count": 1}]
        timeout = evaluator.evaluate(task, (64, 128, 128), timeout_dir, 10, experiment_id=root.name)
    else:
        timeout = json.loads(timeout_result.read_text())
    assert timeout["status"] == "timeout"
    assert timeout["mapping_search"][0]["search_stop_reason"] == "wall_timeout"
    assert not timeout["cost"]["mapping_search"]["counts_complete"]
    summary.update(cases=len(results), timeout_status=timeout["status"],
                   timeout_stop_reason=timeout["mapping_search"][0]["search_stop_reason"])
    write_json(root / "acceptance.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
