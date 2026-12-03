"""Versioned, JSON-serializable contracts shared across RSI components."""
from __future__ import annotations

import math
import pathlib
import uuid

from .common import sha, stable_hash


SCHEMA_VERSION = "1.0"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _is_sha256(value):
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def validate_task_spec(value):
    _require(value.get("schema_version") == SCHEMA_VERSION, "unsupported TaskSpec schema_version")
    _require(isinstance(value.get("task_id"), str) and value["task_id"], "TaskSpec.task_id is required")
    _require(_is_sha256(value.get("fingerprint")),
             "TaskSpec.fingerprint must be a sha256 hex digest")
    _require(value.get("representation") == "DOSA.unique_layer_multiset.v1", "unsupported task representation")
    _require(isinstance(value.get("source_refs"), list) and value["source_refs"], "TaskSpec.source_refs is required")
    _require(isinstance(value.get("features"), dict), "TaskSpec.features must be an object")
    _require(isinstance(value.get("feature_extractor"), str) and value["feature_extractor"],
             "TaskSpec.feature_extractor is required")
    _require(isinstance(value.get("graph"), dict) and isinstance(value["graph"].get("nodes"), list),
             "TaskSpec.graph.nodes is required")
    _require(isinstance(value.get("runtime_bindings", {}).get("layers"), list),
             "TaskSpec runtime layer bindings are required")
    _require(len(value["graph"]["nodes"]) == len(value["runtime_bindings"]["layers"]),
             "TaskSpec graph and runtime bindings must align")
    for source in value["source_refs"]:
        _require(isinstance(source.get("uri"), str) and _is_sha256(source.get("sha256")),
                 "TaskSpec source refs need uri and sha256")
    for node, layer in zip(value["graph"]["nodes"], value["runtime_bindings"]["layers"]):
        _require(node.get("id") == layer.get("name"), "TaskSpec node/runtime binding order mismatch")
        _require(isinstance(node.get("shape"), dict) and all(
            isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in node["shape"].values()),
            "TaskSpec node shape dimensions must be positive integers")
        _require(isinstance(node.get("repeat"), int) and node["repeat"] > 0, "TaskSpec repeat must be positive")
    expected = stable_hash({"representation": value["representation"], "source_refs": value["source_refs"],
                            "feature_extractor": value["feature_extractor"]})
    _require(value["fingerprint"] == expected, "TaskSpec fingerprint does not match its sources/extractor")
    return value


def validate_design_space_spec(value):
    _require(value.get("schema_version") == SCHEMA_VERSION, "unsupported DesignSpaceSpec schema_version")
    _require(isinstance(value.get("space_id"), str) and value["space_id"], "DesignSpaceSpec.space_id is required")
    _require(_is_sha256(value.get("fingerprint")),
             "DesignSpaceSpec.fingerprint must be a sha256 hex digest")
    variables = value.get("variables")
    _require(isinstance(variables, list) and variables, "DesignSpaceSpec.variables is required")
    ids = [v.get("id") for v in variables]
    _require(all(isinstance(x, str) and x for x in ids) and len(set(ids)) == len(ids),
             "DesignSpaceSpec variable ids must be unique strings")
    for variable in variables:
        _require(variable.get("type") == "integer" and isinstance(variable.get("domain"), list)
                 and variable["domain"], "v1 supports non-empty discrete integer variables")
        _require(all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in variable["domain"]),
                 "integer variable domains must be positive integers")
    expected = stable_hash({key: item for key, item in value.items() if key != "fingerprint"})
    _require(value["fingerprint"] == expected, "DesignSpaceSpec fingerprint mismatch")
    candidate_format = value.get("candidate_format")
    _require(candidate_format == "named_values.v1", "unsupported candidate format")
    return value


def validate_experiment_spec(value):
    _require(value.get("schema_version") == SCHEMA_VERSION, "unsupported ExperimentSpec schema_version")
    for field in ("experiment_id", "task_fingerprint", "design_space_fingerprint", "evaluator_protocol_hash"):
        _require(isinstance(value.get(field), str) and value[field], f"ExperimentSpec.{field} is required")
    for field in ("task_fingerprint", "design_space_fingerprint", "evaluator_protocol_hash"):
        _require(_is_sha256(value[field]), f"ExperimentSpec.{field} must be a sha256 digest")
    objective = value.get("objective", {})
    _require(objective.get("id") == "edp_uj_cycle" and objective.get("direction") == "minimize"
             and objective.get("unit") == "uJ*cycle", "unsupported ExperimentSpec objective")
    budget = value.get("budget", {})
    _require(isinstance(budget.get("max_candidate_evaluations"), int)
             and budget["max_candidate_evaluations"] >= 2, "ExperimentSpec candidate budget must be >= 2")
    _require(isinstance(budget.get("wall_seconds"), (int, float)) and budget["wall_seconds"] > 0,
             "ExperimentSpec wall budget must be positive")
    _require(isinstance(value.get("seed"), int) and not isinstance(value["seed"], bool),
             "ExperimentSpec.seed must be an integer")
    _require(_is_sha256(value.get("fingerprint")), "ExperimentSpec.fingerprint must be a sha256 digest")
    expected = stable_hash({key: item for key, item in value.items() if key != "fingerprint"})
    _require(value["fingerprint"] == expected, "ExperimentSpec fingerprint mismatch")
    return value


def validate_evaluation_record(value):
    _require(value.get("schema_version") == SCHEMA_VERSION, "unsupported EvaluationRecord schema_version")
    for field in ("record_id", "candidate_id", "run_id", "experiment_id", "evaluator_protocol_hash"):
        _require(isinstance(value.get(field), str) and value[field], f"EvaluationRecord.{field} is required")
    _require(_is_sha256(value["candidate_id"]) and _is_sha256(value["evaluator_protocol_hash"]),
             "EvaluationRecord candidate/evaluator hashes must be sha256 digests")
    _require(value.get("status") in {"completed", "failed", "timeout", "invalid", "cancelled"},
             "unsupported EvaluationRecord.status")
    _require(isinstance(value.get("candidate_values"), dict) and value["candidate_values"],
             "EvaluationRecord.candidate_values is required")
    _require(_is_sha256(value.get("design_space_fingerprint")),
             "EvaluationRecord.design_space_fingerprint must be a sha256 digest")
    _require(value["candidate_id"] == stable_hash({"space": value["design_space_fingerprint"],
                                                    "candidate": value["candidate_values"]}),
             "EvaluationRecord candidate_id mismatch")
    _require(isinstance(value.get("cost"), dict), "EvaluationRecord.cost is required")
    metrics = value.get("metrics")
    if value["status"] == "completed":
        _require(isinstance(metrics, dict) and all(k in metrics for k in ("cycles", "energy_uj", "edp_uj_cycle")),
                 "completed EvaluationRecord requires complete metrics")
        _require(all(isinstance(metrics[k], (int, float)) and math.isfinite(metrics[k]) and metrics[k] > 0
                     for k in ("cycles", "energy_uj", "edp_uj_cycle")),
                 "EvaluationRecord metrics must be finite and positive")
        _require(value.get("metric_units") == {"cycles": "cycle", "energy_uj": "uJ", "edp_uj_cycle": "uJ*cycle"},
                 "EvaluationRecord metric units do not match v1")
    else:
        _require(metrics is None, "failed EvaluationRecord must not contain partial metrics")
    return value


def make_experiment_spec(run_id, task, design_space, config, evaluator, mode, seed):
    value = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": run_id,
        "task_fingerprint": task["fingerprint"],
        "design_space_fingerprint": design_space["fingerprint"],
        "objective": {"id": "edp_uj_cycle", "direction": "minimize", "unit": "uJ*cycle",
                      "aggregation": "sum(count*cycles)*sum(count*energy_uj)"},
        "constraints": design_space["constraints"],
        "budget": {"max_candidate_evaluations": config["budget"]["max_architecture_evaluations"],
                   "wall_seconds": config["budget"]["wall_seconds"],
                   "verification_reserve": config["budget"]["verification_reserve"]},
        "evaluator_id": evaluator.name,
        "evaluator_protocol_hash": evaluator.protocol_hash,
        "policy": {"controller": mode, "seed": seed},
        "seed": seed,
        "config_fingerprint": stable_hash(config),
    }
    value["fingerprint"] = stable_hash(value)
    return validate_experiment_spec(value)


def make_evaluation_record(raw, candidate, design_space, run_id, experiment_id, evaluator, verify=False):
    canonical_candidate = design_space.candidate_to_dict(candidate)
    metrics = raw.get("metrics") if raw.get("status") == "completed" else None
    status = raw.get("status", "failed")
    if status == "failed" and (raw.get("worker_returncode") == -1 or raw.get("failure_category") == "timeout"):
        status = "timeout"
    if status not in {"completed", "failed", "timeout", "invalid", "cancelled"}:
        status = "failed"
    rows = raw.get("rows", [])
    artifacts = []
    for row in rows:
        for key in ("stats_path", "mapping_path"):
            if row.get(key):
                path = pathlib.Path(row[key])
                artifact = {"uri": str(path), "kind": key.removesuffix("_path")}
                if path.is_file():
                    artifact["sha256"] = sha(path)
                artifacts.append(artifact)
    value = {
        "schema_version": SCHEMA_VERSION,
        "record_id": str(uuid.uuid4()),
        "candidate_id": stable_hash({"space": design_space.fingerprint, "candidate": canonical_candidate}),
        "run_id": run_id,
        "experiment_id": experiment_id,
        "design_space_fingerprint": design_space.fingerprint,
        "candidate_values": canonical_candidate,
        # Compatibility alias for the first demo's vector-shaped consumer API.
        "candidate": list(candidate),
        "status": status,
        "metrics": metrics,
        "metric_units": {"cycles": "cycle", "energy_uj": "uJ", "edp_uj_cycle": "uJ*cycle"} if metrics else None,
        "fidelity": "timeloop_model_replay" if verify else "timeloop_mapper_search",
        "cost": {"wall_seconds": raw.get("wall_seconds", 0),
                 "mapper_calls": raw.get("mapper_invocations", 0),
                 "model_calls": raw.get("model_invocations", 0),
                 "mapping_search": {"attempts": len(raw.get("mapper_search", [])),
                                    "requested_valid_mappings": sum(x.get("requested_valid_mappings", 0)
                                                                     for x in raw.get("mapper_search", [])),
                                    "actual_valid_mappings": sum(x.get("actual_valid_mappings", 0) or 0
                                                                  for x in raw.get("mapper_search", [])),
                                    "counts_complete": all(x.get("count_is_final", False) and
                                                           x.get("actual_valid_mappings") is not None
                                                           for x in raw.get("mapper_search", [])) and
                                                       len(raw.get("mapper_search", [])) == raw.get("mapper_invocations", 0),
                                    "mapper_wall_seconds": sum(x.get("mapper_wall_seconds", 0) or 0
                                                                for x in raw.get("mapper_search", [])),
                                    "seeds": [x["mapper_seed"] for x in raw.get("mapper_search", [])]}},
        "evaluator_id": evaluator.name,
        "evaluator_version": "1.0",
        "evaluator_protocol_hash": evaluator.protocol_hash,
        "failure_category": ("timeout" if status == "timeout" else
                             "tool_error" if status != "completed" else None),
        "error": raw.get("error"),
        "artifact_refs": artifacts,
        "rows": rows,
        "mapping_search": raw.get("mapper_search", []),
        "mapper_invocations": raw.get("mapper_invocations", 0),
        "model_invocations": raw.get("model_invocations", 0),
        "wall_seconds": raw.get("wall_seconds", 0),
        "worker_returncode": raw.get("worker_returncode"),
        "evaluator_hash": evaluator.protocol_hash,
        "artifact_dir": raw.get("artifact_dir"),
    }
    return validate_evaluation_record(value)
