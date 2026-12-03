"""Executor-owned finite action commits and epoch proposal state."""
import copy
import math

from .common import now, stable_hash
from .optimizers import Proposers
from .rsi_controller import validate_action, FiniteActionController
from .workflow import validate_workflow, workflow_fingerprint


class ActionPersistenceError(RuntimeError):
    """State committed but recorder failed: abort, never retry as a rejected proposal."""


def apply_action(executor, action, context, policy_version):
    """Validate completely before mutating. Only the serial evaluation boundary may call this."""
    validate_action(action)
    if executor.action_settings is None or executor.workflow["schema_version"] != "1.1":
        raise ValueError("configure finite actions on a v1.1 executor first")
    original = executor.workflow
    if action["action_id"] in executor.action_ids:
        raise ValueError("duplicate action_id")
    if (action["based_on_revision"] != original["workflow_revision"] or
        context["workflow_state"]["workflow_revision"] != original["workflow_revision"] or
        context.get("action_sequence") != len(executor.action_history) or
        action["state_fingerprint"] != stable_hash(context["workflow_state"])):
        raise ValueError("stale RSI action")
    if context["workflow_state"]["budget"] != executor.ledger.snapshot():
        raise ValueError("stale budget snapshot")
    if action["action"] not in context["allowed_actions"]:
        raise ValueError("action blocked by warmup, cooldown or stage constraints")
    if executor.ledger.snapshot()["active_calls"] or executor.ledger.snapshot()["reserved"]:
        raise ValueError("actions require an idle evaluation boundary")
    stage_id = context["stage_id"]
    if executor.search_stopped or executor.stage_status.get(stage_id) != "running" or stage_id == "verify":
        raise ValueError("actions require a running search stage")
    observed = context["workflow_state"]
    validate_workflow(original, executor.experiment)
    if (observed["workflow_id"] != original["workflow_id"] or
        observed["stage_status"] != executor.stage_status or
        observed["current_stage"] != stage_id or
        observed["candidate_evaluations"] != len(executor.search_records) or
        context["workflow_spec"] != original):
        raise ValueError("stale executor context")
    # Derive permissions from authoritative measured records and settings, not policy input.
    fresh = FiniteActionController(executor, executor.action_settings).context(
        stage_id, executor.search_records, observed, executor.design_space,
        context.get("remaining_search_wall_seconds"))
    if action["action"] not in fresh["allowed_actions"]:
        raise ValueError("action blocked by authoritative warmup or cooldown")
    if "controller_cost" in context:
        # Cost is recorded by the outer runtime; it never grants execution permissions.
        fresh["controller_cost"] = copy.deepcopy(context["controller_cost"])
    context = fresh
    updated = copy.deepcopy(original)
    stages = {s["stage_id"]: s for s in updated["stages"]}
    stage = stages[stage_id]
    kind, payload = action["action"], action["payload"]
    effect = "continue"
    if kind == "modify":
        parameters = payload["parameters"]
        stage["optimizer"]["parameters"].update(parameters)
        if stage["optimizer"] == next(s for s in original["stages"] if s["stage_id"] == stage_id)["optimizer"]:
            raise ValueError("modify must change a parameter")
    elif kind == "reinitialize":
        if payload["strategy"] == "incumbent_neighbors" and context["incumbent"] is None:
            raise ValueError("local initialization requires an incumbent")
        if payload["initial_candidates"] > context["stage_remaining"]:
            raise ValueError("initialization batch exceeds remaining stage budget")
        epoch = stage["epoch"]
        epoch.update(index=epoch["index"] + 1, seed=epoch["seed"] + 104729,
                     initialization=payload["strategy"], initial_candidates=payload["initial_candidates"])
    elif kind == "switch":
        if payload["target_stage"] != context["next_stage"] or executor.stage_status.get(payload["target_stage"]) != "pending":
            raise ValueError("switch must advance to the declared next pending stage")
        effect = "switch"
    elif kind == "reallocate":
        source, target = payload["source_stage"], payload["target_stage"]
        if source == target or "verify" in {source, target} or source not in stages or target not in stages:
            raise ValueError("transfer requires two different search stages")
        if any(executor.stage_status[s] not in {"pending", "running"} for s in (source, target)):
            raise ValueError("cannot modify a finished stage budget")
        amount = payload["amount"]
        if amount > stages[source]["budget"]["candidate_evaluations"] - executor.ledger.spent[source]:
            raise ValueError("transfer exceeds unspent stage budget")
        stages[source]["budget"]["candidate_evaluations"] -= amount
        stages[target]["budget"]["candidate_evaluations"] += amount
    elif kind == "stop":
        effect = "stop"
    revision_event = None
    before_status = dict(executor.stage_status)
    statuses = dict(before_status)
    closed = {key for key, value in statuses.items() if value not in {"running", "pending"}}
    stopped = executor.search_stopped
    if kind == "switch":
        statuses[stage_id] = "stopped"
        closed.add(stage_id)
        target_id = payload["target_stage"]
        # A zero-budget target remains pending; next_search_stage skips it consistently.
        if stages[target_id]["budget"]["candidate_evaluations"] > 0:
            statuses[target_id] = "running"
    elif kind == "stop":
        statuses[stage_id] = "stopped"
        closed.add(stage_id)
        for key in stages:
            if key != "verify" and statuses[key] == "pending":
                statuses[key] = "skipped"
                closed.add(key)
        stopped = True
    if kind != "continue":
        updated["parent_revision"] = original["workflow_revision"]
        updated["workflow_revision"] += 1
        updated["fingerprint"] = workflow_fingerprint(updated)
        validate_workflow(updated, executor.experiment)
        revision_event = {"type": "workflow_revision", "at": now(), "workflow_id": updated["workflow_id"],
                          "parent_revision": updated["parent_revision"], "workflow_revision": updated["workflow_revision"],
                          "decision_event_id": action["action_id"], "workflow_spec": copy.deepcopy(updated),
                          "patch": {"action": kind, "payload": copy.deepcopy(payload)},
                          "reason": action["reason"], "evidence": copy.deepcopy(context), "policy_version": policy_version}
        revision_event["patch"].update(
            before={"stages": copy.deepcopy(original["stages"]), "stage_status": before_status},
            after={"stages": copy.deepcopy(updated["stages"]), "stage_status": dict(statuses)})
    outcome = {"action": copy.deepcopy(action), "effect": effect, "revision_event": revision_event,
               "workflow_revision": updated["workflow_revision"], "stage_id": stage_id,
               "stage_status_before": before_status, "stage_status_after": dict(statuses),
               "policy_version": policy_version,
               "candidate_evaluations_at_action": len(executor.search_records)}
    applied = copy.deepcopy(outcome)
    def commit():
        executor.workflow = updated
        executor.stage_status = dict(statuses)
        executor.search_stopped = stopped
        executor.action_ids.add(action["action_id"])
        executor.action_history.append(applied)
        if kind == "reallocate":
            executor.last_transfer_at[stage_id] = context["stage_evaluations"]
        elif kind != "continue":
            executor.last_change_at[stage_id] = context["stage_evaluations"]
    limits = {key: stage["budget"]["candidate_evaluations"] for key, stage in stages.items()}
    executor.ledger.commit_action(observed["budget"], limits, closed, commit)
    try:
        if revision_event:
            executor.emit("workflow_revision", **{k: v for k, v in revision_event.items() if k != "type"})
        executor.emit("action_applied", **{k: v for k, v in outcome.items() if k != "revision_event"})
    except Exception as exc:
        raise ActionPersistenceError("action committed but recording failed; abort this run") from exc
    return outcome


def propose(executor, stage_id):
    if executor.workflow["schema_version"] != "1.1" or executor.stage_status.get(stage_id) != "running" or executor.search_stopped:
        raise ValueError("proposals require a running finite-action search stage")
    if executor.ledger.spent[stage_id] >= executor.ledger.stage_limits[stage_id]:
        raise ValueError("stage proposal budget exhausted")
    records = executor.search_records
    incumbent = executor.incumbent
    stage = next(s for s in executor.workflow["stages"] if s["stage_id"] == stage_id)
    epoch = stage["epoch"]
    if stage_id == executor.workflow["stages"][0]["stage_id"] and executor.initial_design:
        observed = [r for r in records if r.get("stage_id") == stage_id]
        if len(observed) < len(executor.initial_design):
            candidate = executor.initial_design[len(observed)]
            return candidate, {"method": "coverage_design", "initial_design_index": len(observed)}
    key = (stage_id, epoch["index"])
    if key not in executor.proposers:
        executor.proposers[key] = Proposers(executor.design_space, epoch["seed"])
    proposer = executor.proposers[key]
    epoch_rows = [r for r in records if r.get("stage_id") == stage_id and r.get("optimizer_epoch") == epoch["index"]]
    if len(epoch_rows) < epoch["initial_candidates"]:
        seen = {tuple(r["candidate"]) for r in records}
        available = [c for c in executor.design_space.candidates if c not in seen]
        if not available:
            return None, {"method": "initialization", "exhausted": True}
        if epoch["initialization"] == "incumbent_neighbors":
            center = executor.design_space.encode(incumbent["candidate"])
            available.sort(key=lambda c: sum((x-y)**2 for x, y in zip(executor.design_space.encode(c), center)))
            available = available[:max(1, math.ceil(len(available) * 0.25))]
        return proposer.rng.choice(available), {"method": "initialization", "strategy": epoch["initialization"],
                                               "optimizer_epoch": epoch["index"]}
    optimizer = stage["optimizer"]
    return proposer.ask(optimizer["selected_id"], records, optimizer["parameters"].get("mutation_rate", 0.4),
                        optimizer["parameters"].get("acquisition_beta", 1.5))
