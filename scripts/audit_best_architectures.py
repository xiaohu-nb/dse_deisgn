"""Compare saved best architectures and per-layer mappings, without new searches."""
import argparse
import csv
import json
import pathlib

import yaml

from rsi_demo.common import sha, stable_hash, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--dosa-root", type=pathlib.Path, required=True)
    args = parser.parse_args()
    root = args.directory.resolve()
    trials = []
    for trial in sorted(root.glob("*/result.json")):
        result = json.loads(trial.read_text())
        summary = json.loads((pathlib.Path(result["directory"])/"summary.json").read_text())
        best = summary["best"]
        mappings = []
        for row in best["rows"]:
            path = pathlib.Path(row["mapping_path"])
            body = yaml.safe_load(path.read_text())
            mappings.append({"layer": row["layer"], "count": row["count"], "cycles": row["cycles"],
                             "energy_uj": row["energy_uj"], "path": str(path), "file_sha256": sha(path),
                             "mapping_semantics_sha256": stable_hash(body.get("mapping", body))})
        hw_path = pathlib.Path(best["artifact_dir"])/"hardware"
        arch_files = sorted(hw_path.glob("*/arch.yaml"))
        arch = yaml.safe_load(arch_files[0].read_text())
        first_best = next(i+1 for i,r in enumerate(summary["evaluations"])
                          if r["status"]=="completed" and r["metrics"]["edp_uj_cycle"]==best["metrics"]["edp_uj_cycle"])
        trials.append({"trial_id": result["trial_id"], "seed": result["seed"], "candidate": best["candidate"],
                       "metrics": best["metrics"], "first_final_best_at": first_best,
                       "hardware_path": str(arch_files[0]), "hardware_semantics_sha256": stable_hash(arch),
                       "mapping_set_sha256": stable_hash([(r["layer"],r["mapping_semantics_sha256"]) for r in mappings]),
                       "mapping_file_set_sha256": stable_hash([(r["layer"],r["file_sha256"]) for r in mappings]),
                       "mappings": mappings})
    by_seed = {}
    for seed in sorted({x["seed"] for x in trials}):
        selected = [x for x in trials if x["seed"]==seed]
        groups = {}
        for x in selected:
            key = stable_hash({"candidate":x["candidate"],"hardware":x["hardware_semantics_sha256"],
                               "mapping_set":x["mapping_set_sha256"],"metrics":x["metrics"]})
            groups.setdefault(key,[]).append(x["trial_id"])
        by_seed[str(seed)] = list(groups.values())
    history = []
    counts_path = args.dosa_root/"dataset/workloads/resnet50/layer_count.yaml"
    count_dict = yaml.safe_load(counts_path.read_text())
    # Preserve the best row per shape when an export contains multiple mapping candidates.
    for path in sorted((args.dosa_root/"output_dir").glob("gd_results_resnet50*.csv")):
        with path.open() as stream:
            raw = list(csv.DictReader(stream))
        per_shape = {}
        for row in raw:
            try:
                dims = [int(float(row[f"prob.{k}"])) for k in ("R","S","P","Q","C","K","N","Wstride","Hstride","Wdilation","Hdilation")]
                key = "_".join(map(str,dims))
                score = float(row["target.cycle"])*float(row["target.energy"])
                if key not in per_shape or score < float(per_shape[key]["target.cycle"])*float(per_shape[key]["target.energy"]):
                    per_shape[key]=row
            except (KeyError,ValueError):
                continue
        cycles=energy=0
        for key,row in per_shape.items():
            count=count_dict.get(key,0)
            count=count.get("count",0) if isinstance(count,dict) else count
            cycles+=float(row["target.cycle"])*count
            energy+=float(row["target.energy"])*count
        if not per_shape:
            continue
        sample=next(iter(per_shape.values()))
        units_ratio = [float(r["target.cycle"])*float(r["target.energy"])/float(r["target.edp"])
                       for r in per_shape.values() if float(r.get("target.edp",0))>0]
        history.append({"path":str(path),"sha256":sha(path),"rows":len(raw),"unique_shapes":len(per_shape),
                        "covers_all_shapes":set(per_shape)==set(count_dict),
                        "weighted_cycles":cycles,"weighted_energy_uj":energy,"weighted_edp_uj_cycle":cycles*energy,
                        "per_row_edp_scale_ratios": [min(units_ratio),max(units_ratio)] if units_ratio else None,
                        "hardware_fields":{k:v for k,v in sample.items() if k.startswith("arch.")}})
    history.sort(key=lambda r:r["weighted_edp_uj_cycle"])
    rsi_history = []
    for path in sorted((args.dosa_root/"rsi/runs").glob("*/output/gd_best_result_resnet50.txt")):
        try:
            rsi_history.append({"path":str(path),"edp_uj_cycle":float(path.read_text().strip()),"sha256":sha(path)})
        except ValueError:
            continue
    rsi_history.sort(key=lambda r:r["edp_uj_cycle"])
    write_json(root/"best-architecture-audit.json",{"trials":trials,"identical_best_by_seed":by_seed,
                                                "dosa_history":history,"dosa_rsi_saved_best":rsi_history})
    print(json.dumps({"trials":[{k:v for k,v in x.items() if k not in {"mappings"}} for x in trials],
                      "identical_best_by_seed":by_seed,
                      "dosa_history_top3":history[:3]},indent=2))


if __name__=="__main__":
    main()
