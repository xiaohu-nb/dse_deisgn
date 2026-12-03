"""Bounded measured evidence for the policy; no tool access or execution authority."""
import copy
import itertools
import math
from collections import deque

def best_edp(records):
    return min((r["metrics"]["edp_uj_cycle"] for r in records if r["status"] == "completed"), default=None)


def candidate_view(record, space):
    return {"record_id": record.get("record_id"), "candidate": space.candidate_to_dict(record["candidate"]),
            "status": record["status"], "edp_uj_cycle": (record["metrics"]["edp_uj_cycle"]
                                                       if record["status"] == "completed" else None),
            "stage_id": record.get("stage_id"), "optimizer": record.get("optimizer"),
            "optimizer_epoch": record.get("optimizer_epoch"),
            "workflow_revision": record.get("workflow_revision"),
            "wall_seconds": record.get("wall_seconds"), "failure_category": record.get("failure_category"),
            "evaluator_protocol_hash": record.get("evaluator_protocol_hash")}


class ShortTermMemory:
    """Run-local applied/rejected decisions; outcomes stop at the next applied action."""
    def __init__(self, limit=6):
        self.entries = deque(maxlen=limit)
        self.limit = limit

    def observe(self, event, records):
        kind = event["type"]
        if kind not in {"action_applied", "action_rejected"}:
            return
        action = event.get("action") if kind == "action_applied" else event.get("request")
        if not isinstance(action, dict):
            action = {}
        if kind == "action_applied":
            for entry in reversed(self.entries):
                if entry["status"] == "applied":
                    entry.setdefault("end_evaluation_index", len(records))
                    break
        self.entries.append({"action_id": action.get("action_id"), "action": action.get("action"),
                             "payload": copy.deepcopy(action.get("payload", {})),
                             "reason": str(action.get("reason", ""))[:500],
                             "expected_risk": str(action.get("expected_risk", ""))[:300],
                             "status": "applied" if kind == "action_applied" else "rejected",
                             "stage_id": event.get("stage_id"), "policy_version": event.get("policy_version"),
                             "rejection_reason": str(event.get("error", ""))[:300] or None,
                             "start_evaluation_index": len(records), "incumbent_before": best_edp(records)})

    def snapshot(self, records):
        entries = copy.deepcopy(list(self.entries))
        for entry in entries:
            if entry["status"] != "applied":
                entry["outcome"] = None
                continue
            rows = records[entry["start_evaluation_index"]:entry.get("end_evaluation_index", len(records))]
            before, after = entry["incumbent_before"], best_edp(rows)
            after = min(v for v in (before, after) if v is not None) if before is not None or after is not None else None
            entry["outcome"] = {"evaluations": len(rows), "successful": sum(r["status"] == "completed" for r in rows),
                                "incumbent_after": after,
                                "relative_improvement": (max(0, (before-after)/before)
                                                         if before is not None and after is not None else None),
                                "evaluation_wall_seconds": sum(r.get("wall_seconds", 0) for r in rows),
                                "mapper_calls": sum(r.get("cost", {}).get("mapper_calls", 0) for r in rows),
                                "window_closed": "end_evaluation_index" in entry}
        return {"schema_version": "1.0", "scope": "current_run_only", "max_entries": self.limit,
                "interpretation": "Measured followup until the next applied action; association is not causal benefit.",
                "entries": entries}


def optimizer_diagnostics(executor, stage_id, space):
    stage = next(s for s in executor.workflow["stages"] if s["stage_id"] == stage_id)
    method = stage["optimizer"]["selected_id"]
    good = sorted((r for r in executor.search_records if r["status"] == "completed"),
                  key=lambda r: r["metrics"]["edp_uj_cycle"])
    result = {"optimizer": method, "stage_id": stage_id, "optimizer_epoch": stage["epoch"]["index"],
              "current_parameters": copy.deepcopy(stage["optimizer"].get("parameters", {}))}
    if method == "ga":
        elites = good[:max(2, len(good)//2)]
        coordinates = [space.encode(r["candidate"]) for r in elites]
        distances = [math.sqrt(sum((a-b)**2 for a, b in zip(x, y))/len(space.axes))
                     for x, y in itertools.combinations(coordinates, 2)]
        result.update(available=bool(elites), source="shared_history_elite_pool_used_by_current_ga",
                      elite_count=len(elites), unique_elites=len({tuple(r["candidate"]) for r in elites}),
                      mean_pairwise_distance=sum(distances)/len(distances) if distances else None,
                      distance_units="RMS distance in normalized log coordinates",
                      allele_counts={key: len({r["candidate"][i] for r in elites})
                                     for i, key in enumerate(space.variable_ids)},
                      limitation="This GA derives parents from shared history; it has no persistent population.")
    elif method == "bo":
        proposer = executor.proposers.get((stage_id, stage["epoch"]["index"]))
        cached = getattr(proposer, "last_diagnostics", None)
        result.update(available=cached is not None, source="last_proposal_in_current_epoch",
                      measurement=copy.deepcopy(cached),
                      evaluations_since_last_proposal=(len(executor.search_records) - cached["history_size_at_proposal"]
                                                       if cached else None),
                      limitation="GP uncertainty is in log EDP units; it is not calibrated hardware measurement noise.")
    else:
        result.update(available=False, source=None, reason="Random proposer has no population or predictive model.")
    return result


def enrich_context(context, executor, space, task, evaluator, memory):
    records = executor.search_records
    good = sorted((r for r in records if r["status"] == "completed"), key=lambda r: r["metrics"]["edp_uj_cycle"])
    unique = []
    seen = set()
    for record in good:
        key = tuple(record["candidate"])
        if key not in seen:
            unique.append(record)
            seen.add(key)
    context.update(decision_context_version="1.0", recent_observations=[candidate_view(r, space) for r in records[-10:]],
                   top_candidates=[candidate_view(r, space) for r in unique[:5]],
                   optimizer_diagnostics=optimizer_diagnostics(executor, context["stage_id"], space),
                   short_term_memory=memory.snapshot(records),
                   task_summary={"task_id": task["task_id"], "fingerprint": task["fingerprint"],
                                 "features": copy.deepcopy(task.get("features", {}))},
                   design_space_summary=copy.deepcopy(space.to_spec()),
                   objective={"id": "edp_uj_cycle", "direction": "minimize", "unit": "uJ*cycle"},
                   evaluation_protocol={"hash": evaluator.protocol_hash,
                                        "settings": {k: evaluator.config["evaluator"][k]
                                                     for k in ("name", "mapper_algorithm", "mapping_samples", "mapping_seed", "threads")
                                                     if k in getattr(evaluator, "config", {}).get("evaluator", {})},
                                        "warning": "Mapping search is approximate; a plateau does not prove convergence."})
    return context
