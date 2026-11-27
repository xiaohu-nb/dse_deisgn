from __future__ import annotations

import math
import pathlib

import yaml

from .common import sha, stable_hash
from .specs import SCHEMA_VERSION, validate_task_spec


def load_task(dosa_root, name):
    directory = (pathlib.Path(dosa_root) / "dataset/workloads" / name).resolve()
    base = (pathlib.Path(dosa_root) / "dataset/workloads").resolve()
    if directory.parent != base:
        raise ValueError("workload must be a direct child of DOSA dataset/workloads")
    unique_path = directory / "unique_layers.yaml"
    names = yaml.safe_load(unique_path.read_text())
    count_path = directory / "layer_count.yaml"
    counts = yaml.safe_load(count_path.read_text()) if count_path.exists() else {}
    layers, source_hashes = [], {str(unique_path): sha(unique_path)}
    source_refs = [{"uri": f"dosa:dataset/workloads/{name}/unique_layers.yaml", "sha256": sha(unique_path)}]
    if count_path.exists():
        source_hashes[str(count_path)] = sha(count_path)
        source_refs.append({"uri": f"dosa:dataset/workloads/{name}/layer_count.yaml", "sha256": sha(count_path)})
    for item in names:
        path = (directory / f"{item}.yaml").resolve()
        if path.parent != directory:
            raise ValueError("layer paths must stay within their workload directory")
        q = yaml.safe_load(path.read_text())["problem"]
        q = q.get("instance", q)
        dims = [int(q[k]) for k in ("R", "S", "P", "Q", "C", "K", "N")]
        if any(x <= 0 for x in dims):
            raise ValueError("layer dimensions must be positive")
        key = "_".join(map(str, dims + [int(q[k]) for k in ("Wstride", "Hstride", "Wdilation", "Hdilation")]))
        raw_count = counts[key] if count_path.exists() else 1
        count = int(raw_count.get("count", 0) if isinstance(raw_count, dict) else raw_count)
        if count <= 0:
            raise ValueError("repeat count must be positive")
        layers.append({"name": item, "path": str(path), "count": count, "dimensions": dict(zip("RSPQCKN", dims))})
        source_hashes[str(path)] = sha(path)
        source_refs.append({"uri": f"dosa:dataset/workloads/{name}/{item}.yaml", "sha256": sha(path)})
    if not layers:
        raise ValueError("workload contains no layers")
    total_repeats = sum(x["count"] for x in layers)
    macs = sum(math.prod(x["dimensions"].values()) * x["count"] for x in layers)
    matrix_fraction = sum(x["count"] for x in layers if x["dimensions"]["R"] * x["dimensions"]["S"] == 1) / total_repeats
    mean_channels = sum((x["dimensions"]["C"] + x["dimensions"]["K"]) * x["count"] for x in layers) / total_repeats
    features = {"unique_layers": len(layers), "layer_instances": total_repeats,
                "total_macs": macs, "matrix_fraction": matrix_fraction, "mean_channels": mean_channels}
    representation = "DOSA.unique_layer_multiset.v1"
    feature_extractor = "dosa_layer_features.v1"
    fingerprint = stable_hash({"representation": representation, "source_refs": source_refs,
                               "feature_extractor": feature_extractor})
    task = {
        "schema_version": SCHEMA_VERSION,
        "task_id": name,
        "fingerprint": fingerprint,
        "representation": representation,
        "source_refs": source_refs,
        "graph": {"kind": "unique_operator_multiset", "edges_available": False,
                  "nodes": [{"id": layer["name"], "op": "dosa.problem", "shape": layer["dimensions"],
                             "repeat": layer["count"]} for layer in layers]},
        "features": features,
        "feature_extractor": feature_extractor,
        "runtime_bindings": {"layers": layers},
        "scope": "operator-shape mapping; no end-to-end framework execution or inter-layer overlap",
        # Compatibility aliases retained for the initial demo's saved records and adapters.
        "id": name,
        "layers": layers,
        "source_hashes": source_hashes,
        "format": "DOSA-cnn-layer-v1",
    }
    return validate_task_spec(task)


def distance(a, b):
    return (abs(math.log10(max(a["total_macs"], 1)) - math.log10(max(b["total_macs"], 1))) / 12
            + abs(a["matrix_fraction"] - b["matrix_fraction"])
            + abs(math.log2(max(a["mean_channels"], 1)) - math.log2(max(b["mean_channels"], 1))) / 12)
