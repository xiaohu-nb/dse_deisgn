"""Recompute legacy probe aggregates from unweighted native per-layer records.

Original cases and analyses are preserved; corrected artifacts have separate names.
"""
import argparse
import json
import pathlib

from rsi_demo.common import now, sha, write_json
from scripts.mapping_budget_probe import analyze, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=pathlib.Path)
    args = parser.parse_args()
    root = args.run_directory.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    rows = []
    for path in sorted((root / "cases").glob("*/result.json")):
        case = json.loads(path.read_text())
        evaluation = pathlib.Path(case["artifact_dir"]) / "evaluation.json"
        record = json.loads(evaluation.read_text())
        if case["status"] == "completed":
            native = record["rows"][0]
            cycles, energy = native["cycles"], native["energy_uj"]
            case.update(cycles=cycles, energy_uj=energy, edp_uj_cycle=cycles * energy)
        case["source_result"] = {"path": str(path), "sha256": sha(path)}
        case["source_evaluation"] = {"path": str(evaluation), "sha256": sha(evaluation)}
        rows.append(case)
    analysis = analyze(manifest, rows)
    analysis["correction"] = {"at": now(), "reason": "Remove duplicate layer occurrence weighting",
                              "input": "native per-layer rows; weight once only when aggregating",
                              "original_analysis_sha256": sha(root / "analysis.json")}
    write_json(root / "corrected-cases.json", rows)
    write_json(root / "corrected-analysis.json", analysis)
    (root / "corrected-report.md").write_text(
        "# Corrected aggregation: use these values instead of the original aggregate tables\n\n" +
        report(manifest, analysis), encoding="utf-8")
    print(json.dumps({"run": str(root), "rank": analysis["median_hardware_rank"]}))


if __name__ == "__main__":
    main()
