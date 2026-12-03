"""Minimal executable workflow, append-only revisions, and candidate budget ledger."""
from __future__ import annotations

import copy
import functools
import math
import re
import threading
import uuid

from .common import now, stable_hash
from .specs import validate_evaluation_record, validate_experiment_spec


OPTIMIZERS = {"random", "ga", "bo"}
PARAMETER_BOUNDS = {"mutation_rate": (0.1, 0.8), "acquisition_beta": (0.5, 3.0)}
WORKFLOW_SCHEMA_VERSION = "1.0"
STATE_SCHEMA_VERSION = "1.0"
RSI_ACTIONS = ["continue", "modify", "reinitialize", "switch", "reallocate", "stop"]


def build_workflow(run_id, task, design_space, experiment, mode, initialization=None, template=None):
    """Create an immutable experiment envelope with search and reserved verify stages."""
    if mode not in {"adaptive", "llm", "workflow", *OPTIMIZERS}:
        raise ValueError(f"unsupported workflow controller: {mode}")
    total = experiment["budget"]["max_candidate_evaluations"]
    reserve = experiment["budget"]["verification_reserve"]
    if type(reserve) is not int or reserve != 1 or reserve >= total:
        raise ValueError("v1 verification reserve must be exactly one and smaller than total candidate budget")
    search_budget = total - reserve
    workflow = {
        "schema_version": WORKFLOW_SCHEMA_VERSION,
        "workflow_id": f"workflow-{run_id}",
        "workflow_revision": 0,
        "parent_revision": None,
        "experiment_ref": experiment["experiment_id"],
        "task_fingerprint": task["fingerprint"],
        "design_space_fingerprint": design_space["fingerprint"],
        "initialization": copy.deepcopy(initialization or {"strategy": "random", "prior_ref": None}),
        "evaluation": {"strategy": "timeloop_only", "evaluator_id": experiment["evaluator_id"],
                       "evaluator_protocol_hash": experiment["evaluator_protocol_hash"]},
        "controller": {"mode": mode, "allowed_actions": ["continue", "modify", "switch"]},
        "stages": [
            {"stage_id": "search", "action": "optimize",
             "optimizer": {"selection": "controller_selected",
                           "selected_id": mode if mode in OPTIMIZERS else None,
                           "allowed": sorted(OPTIMIZERS), "parameters": {}},
             "input_contract": ["TaskSpec", "DesignSpaceSpec", "WorkflowState", "EvaluationRecord[]"],
             "output_contract": ["CandidateProposal[]", "EvaluationRecord[]"],
             "budget": {"candidate_evaluations": search_budget},
             "transition": {"on_budget_exhausted": "verify", "on_stop": "verify"}},
            {"stage_id": "verify", "action": "verify_incumbent",
             "optimizer": None,
             "input_contract": ["incumbent", "saved_mappings"],
             "output_contract": ["verification_record"],
             "budget": {"candidate_evaluations": reserve},
             "transition": {"on_complete": "complete", "on_no_incumbent": "skip"}},
        ],
        "total_budget": {"unit": "candidate_evaluations", "maximum": total},
        "control": {"timeloop_rng": "unknown_or_uncontrolled", "revision_policy": "append_only"},
    }
    if template is not None:
        if mode != "workflow" or workflow["initialization"]["strategy"] != "random":
            raise ValueError("fixed workflow templates require workflow mode without memory")
        if not isinstance(template, dict) or set(template) != {"schema_version", "stages"} or template["schema_version"] != "1.0":
            raise ValueError("workflow template needs only schema_version=1.0 and stages")
        if not isinstance(template["stages"], list) or not template["stages"]:
            raise ValueError("workflow template needs search stages")
        search_stages = []
        for item in template["stages"]:
            if not isinstance(item, dict) or set(item) - {"stage_id", "optimizer", "parameters", "candidate_evaluations"}:
                raise ValueError("unsupported workflow template stage fields")
            if not {"stage_id", "optimizer", "candidate_evaluations"} <= set(item):
                raise ValueError("workflow template stage is incomplete")
            stage = copy.deepcopy(workflow["stages"][0])
            stage.update(stage_id=item["stage_id"], optimizer={"selection": "fixed",
                         "selected_id": item["optimizer"], "allowed": [item["optimizer"]],
                         "parameters": item.get("parameters", {})},
                         budget={"candidate_evaluations": item["candidate_evaluations"]})
            search_stages.append(stage)
        workflow["stages"] = search_stages + [workflow["stages"][-1]]
        workflow["controller"]["allowed_actions"] = ["continue"]
        for i, stage in enumerate(search_stages):
            next_id = workflow["stages"][i + 1]["stage_id"]
            stage["transition"] = {"on_budget_exhausted": next_id, "on_stop": "verify"}
    elif mode == "workflow":
        raise ValueError("workflow mode requires a template")
    workflow["fingerprint"] = workflow_fingerprint(workflow)
    validate_workflow(workflow, experiment)
    return workflow


def workflow_fingerprint(workflow):
    body = {key: value for key, value in workflow.items()
            if key != "fingerprint"}
    return stable_hash(body)


def validate_workflow(workflow, experiment):
    validate_experiment_spec(experiment)
    fields = {"schema_version", "workflow_id", "workflow_revision", "parent_revision", "experiment_ref",
              "task_fingerprint", "design_space_fingerprint", "initialization", "evaluation",
              "controller", "stages", "total_budget", "control", "fingerprint"}
    if not isinstance(workflow, dict) or set(workflow) != fields:
        raise ValueError("unsupported or missing WorkflowSpec fields")
    rsi = workflow.get("schema_version") == "1.1"
    if workflow.get("schema_version") not in {WORKFLOW_SCHEMA_VERSION, "1.1"}:
        raise ValueError("unsupported WorkflowSpec schema_version")
    if workflow.get("experiment_ref") != experiment["experiment_id"]:
        raise ValueError("WorkflowSpec must reference its frozen ExperimentSpec")
    if workflow.get("task_fingerprint") != experiment["task_fingerprint"]:
        raise ValueError("WorkflowSpec task fingerprint mismatch")
    if workflow.get("design_space_fingerprint") != experiment["design_space_fingerprint"]:
        raise ValueError("WorkflowSpec design-space fingerprint mismatch")
    if workflow.get("fingerprint") != workflow_fingerprint(workflow):
        raise ValueError("WorkflowSpec fingerprint mismatch")
    if workflow.get("total_budget", {}).get("unit") != "candidate_evaluations":
        raise ValueError("unsupported workflow budget unit")
    maximum = workflow["total_budget"].get("maximum")
    if type(maximum) is not int or maximum <= 0 or maximum > experiment["budget"]["max_candidate_evaluations"]:
        raise ValueError("WorkflowSpec budget exceeds ExperimentSpec")
    stages = workflow.get("stages")
    if not isinstance(stages, list) or len(stages) < 2 or not all(isinstance(s, dict) for s in stages):
        raise ValueError("WorkflowSpec needs search and verification stages")
    ids = [s.get("stage_id") for s in stages]
    if not all(isinstance(s, str) and re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", s) for s in ids) or len(set(ids)) != len(ids):
        raise ValueError("WorkflowSpec needs uniquely identified stages")
    if any(type(s.get("budget", {}).get("candidate_evaluations")) is not int or
           s["budget"]["candidate_evaluations"] < (0 if rsi else 1) for s in stages):
        raise ValueError("invalid stage candidate budget")
    if sum(s.get("budget", {}).get("candidate_evaluations", -1) for s in stages) != maximum:
        raise ValueError("stage candidate budgets must sum to workflow total")
    if workflow["evaluation"] != {"strategy": "timeloop_only", "evaluator_id": experiment["evaluator_id"],
                                  "evaluator_protocol_hash": experiment["evaluator_protocol_hash"]}:
        raise ValueError("WorkflowSpec cannot change evaluator protocol")
    initialization = workflow["initialization"]
    if (set(initialization) != {"strategy", "prior_ref"} or
        initialization["strategy"] not in ({"random", "historical_prior", "coverage_design"} if rsi else {"random", "historical_prior"}) or
        (initialization["strategy"] == "random" and initialization["prior_ref"] is not None) or
        (initialization["strategy"] in {"historical_prior", "coverage_design"} and not isinstance(initialization["prior_ref"], str))):
        raise ValueError("unsupported workflow initialization")
    revision = workflow["workflow_revision"]
    if type(revision) is not int or revision < 0 or workflow["parent_revision"] != (revision - 1 if revision else None):
        raise ValueError("invalid workflow revision chain")
    if not isinstance(workflow["workflow_id"], str) or not workflow["workflow_id"]:
        raise ValueError("workflow_id is required")
    mode = workflow["controller"].get("mode")
    expected_actions = RSI_ACTIONS if rsi else ["continue"] if mode == "workflow" else ["continue", "modify", "switch"]
    modes = {"rsi-rule", "rsi-fixed", "rsi-llm"} if rsi else {"workflow", "adaptive", "llm", *OPTIMIZERS}
    if mode not in modes or workflow["controller"] != {"mode": mode, "allowed_actions": expected_actions}:
        raise ValueError("unsupported workflow controller")
    if workflow["control"] != {"timeloop_rng": "unknown_or_uncontrolled", "revision_policy": "append_only"}:
        raise ValueError("unsupported workflow control")
    for i, stage in enumerate(stages):
        stage_fields = {"stage_id", "action", "optimizer", "input_contract", "output_contract", "budget", "transition"}
        if rsi and i < len(stages) - 1:
            stage_fields.add("epoch")
        if set(stage) != stage_fields:
            raise ValueError("unsupported workflow stage fields")
        if set(stage["budget"]) != {"candidate_evaluations"}:
            raise ValueError("unsupported stage budget")
        if i == len(stages) - 1:
            if (stage["stage_id"] != "verify" or stage["action"] != "verify_incumbent" or
                stage["optimizer"] is not None or stage["budget"]["candidate_evaluations"] != 1 or
                stage["transition"] != {"on_complete": "complete", "on_no_incumbent": "skip"} or
                stage["input_contract"] != ["incumbent", "saved_mappings"] or
                stage["output_contract"] != ["verification_record"]):
                raise ValueError("v1 requires one final reserved verify stage")
            continue
        if (stage["action"] != "optimize" or stage["stage_id"] == "verify" or
            stage["transition"] != {"on_budget_exhausted": ids[i+1], "on_stop": "verify"} or
            stage["input_contract"] != ["TaskSpec", "DesignSpaceSpec", "WorkflowState", "EvaluationRecord[]"] or
            stage["output_contract"] != ["CandidateProposal[]", "EvaluationRecord[]"]):
            raise ValueError("unsupported linear search stage or transition")
        if rsi:
            epoch = stage["epoch"]
            if (not isinstance(epoch, dict) or set(epoch) != {"index", "seed", "initialization", "initial_candidates"} or
                type(epoch["index"]) is not int or epoch["index"] < 0 or type(epoch["seed"]) is not int or
                epoch["initialization"] not in {"optimizer", "global_random", "incumbent_neighbors"} or
                type(epoch["initial_candidates"]) is not int or not 0 <= epoch["initial_candidates"] <= 3):
                raise ValueError("invalid optimizer epoch")
            if (epoch["initialization"] == "optimizer") != (epoch["initial_candidates"] == 0):
                raise ValueError("epoch initialization must match its batch size")
        optimizer = stage.get("optimizer")
        if not isinstance(optimizer, dict) or set(optimizer) != {"selection", "selected_id", "allowed", "parameters"}:
            raise ValueError("invalid optimizer contract")
        if optimizer["selection"] not in {"fixed", "controller_selected"}:
            raise ValueError("unsupported workflow optimizer selection mode")
        if rsi and (optimizer["selection"] != "fixed" or optimizer["allowed"] != [optimizer["selected_id"]]):
            raise ValueError("RSI uses one declared optimizer per stage; switch advances stages")
        if mode == "workflow" and optimizer["selection"] != "fixed":
            raise ValueError("template workflows require fixed optimizer stages")
        allowed = optimizer["allowed"]
        if not isinstance(allowed, list) or not allowed or any(o not in OPTIMIZERS for o in allowed):
            raise ValueError("workflow includes unregistered optimizers")
        if optimizer["selected_id"] is not None and optimizer["selected_id"] not in allowed:
            raise ValueError("selected optimizer is not allowed")
        if optimizer["selection"] == "fixed" and (optimizer["selected_id"] is None or mode not in {"workflow", "rsi-rule", "rsi-fixed", "rsi-llm"}):
            raise ValueError("fixed workflow optimizer must be registered in workflow mode")
        _validate_parameters(optimizer["parameters"])
        if optimizer["selection"] == "fixed":
            applicable = {"ga": {"mutation_rate"}, "bo": {"acquisition_beta"}, "random": set()}
            if set(optimizer["parameters"]) - applicable[optimizer["selected_id"]]:
                raise ValueError("parameter does not apply to selected optimizer")
    return workflow


def build_rsi_workflow(run_id, task, design_space, experiment, template, mode="rsi-rule"):
    """Bind a fixed-stage plan to a finite-action controller; v1.0 readers remain unchanged."""
    workflow = build_workflow(run_id, task, design_space, experiment, "workflow", template=template)
    workflow["schema_version"] = "1.1"
    workflow["controller"] = {"mode": mode, "allowed_actions": RSI_ACTIONS}
    for i, stage in enumerate(workflow["stages"][:-1]):
        stage["epoch"] = {"index": 0, "seed": experiment["seed"] + 10007 * i,
                          "initialization": "optimizer", "initial_candidates": 0}
    # The method is fixed within a stage. Switching advances to the declared next stage.
    workflow["fingerprint"] = workflow_fingerprint(workflow)
    return validate_workflow(workflow, experiment)


def _validate_parameters(parameters):
    if not isinstance(parameters, dict):
        raise ValueError("optimizer parameters must be an object")
    for name, value in parameters.items():
        if name not in PARAMETER_BOUNDS:
            raise ValueError(f"optimizer parameter is not policy-tunable: {name}")
        low, high = PARAMETER_BOUNDS[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"optimizer parameter out of range: {name}")


def revise_workflow(workflow, experiment, stage_id, *, optimizer_id=None, parameters=None,
                    stage_status="running", decision_event_id):
    """Append a safe revision; frozen experiment fields and started-stage budgets are immutable."""
    if stage_status not in {"pending", "ready", "running"}:
        raise ValueError("completed/failed stages cannot be revised")
    updated = copy.deepcopy(workflow)
    stage = next((s for s in updated["stages"] if s["stage_id"] == stage_id), None)
    if stage is None or stage["action"] != "optimize":
        raise ValueError("only registered optimizer stages can be revised")
    optimizer = stage["optimizer"]
    if optimizer["selection"] == "fixed":
        raise ValueError("fixed workflow stages cannot be revised")
    if optimizer_id is not None:
        if optimizer_id not in optimizer["allowed"]:
            raise ValueError("optimizer is not permitted by this WorkflowSpec")
        optimizer["selected_id"] = optimizer_id
    if parameters is not None:
        _validate_parameters(parameters)
        optimizer["parameters"] = dict(parameters)
    previous = workflow["workflow_revision"]
    updated["parent_revision"] = previous
    updated["workflow_revision"] = previous + 1
    updated["fingerprint"] = workflow_fingerprint(updated)
    validate_workflow(updated, experiment)
    event = {"type": "workflow_revision", "workflow_id": updated["workflow_id"],
             "parent_revision": previous, "workflow_revision": updated["workflow_revision"],
             "decision_event_id": decision_event_id, "stage_id": stage_id,
             "optimizer_id": optimizer_id, "parameters": parameters, "at": now(),
             "fingerprint": updated["fingerprint"], "workflow_spec": copy.deepcopy(updated),
             "patch": {"before": copy.deepcopy(next(s for s in workflow["stages"] if s["stage_id"] == stage_id)["optimizer"]),
                       "after": copy.deepcopy(optimizer)}}
    return updated, event


class BudgetLedger:
    """Atomic candidate-evaluation accounting; each started call is spent even on failure."""
    def __init__(self, workflow):
        self.total = workflow["total_budget"]["maximum"]
        self.stage_limits = {s["stage_id"]: s["budget"]["candidate_evaluations"] for s in workflow["stages"]}
        self.spent = {key: 0 for key in self.stage_limits}
        self.reserved = {key: 0 for key in self.stage_limits}
        self.mapper_calls = 0
        self.model_calls = 0
        self.unknown_cost_calls = 0
        self._reservations = {}
        self._active = {}
        self._lock = threading.RLock()
        self._closed_stages = set()

    def reserve(self, stage_id):
        with self._lock:
            if stage_id not in self.stage_limits:
                raise ValueError(f"unknown workflow stage: {stage_id}")
            if stage_id in self._closed_stages:
                return None
            total_used = sum(self.spent.values()) + sum(self.reserved.values())
            stage_used = self.spent[stage_id] + self.reserved[stage_id]
            if total_used >= self.total or stage_used >= self.stage_limits[stage_id]:
                return None
            token = str(uuid.uuid4())
            self._reservations[token] = stage_id
            self.reserved[stage_id] += 1
            return token

    def start(self, token):
        with self._lock:
            stage_id = self._reservations.pop(token, None)
            if stage_id is None:
                raise ValueError("unknown or already completed budget reservation")
            self.reserved[stage_id] -= 1
            self.spent[stage_id] += 1
            self._active[token] = stage_id

    def finish(self, token, record=None):
        with self._lock:
            if self._active.pop(token, None) is None:
                raise ValueError("unknown or already completed started call")
            if record:
                self.mapper_calls += record["cost"]["mapper_calls"]
                self.model_calls += record["cost"]["model_calls"]
            else:
                self.unknown_cost_calls += 1

    def release(self, token):
        with self._lock:
            stage_id = self._reservations.pop(token, None)
            if stage_id is None:
                raise ValueError("unknown or already completed budget reservation")
            self.reserved[stage_id] -= 1

    def reallocate(self, source, target, amount):
        """Move only unspent capacity between open search stages; never touch verify."""
        with self._lock:
            if source == target or source == "verify" or target == "verify":
                raise ValueError("budget transfer requires two distinct search stages")
            if source not in self.stage_limits or target not in self.stage_limits:
                raise ValueError("unknown transfer stage")
            if source in self._closed_stages or target in self._closed_stages:
                raise ValueError("cannot transfer a closed stage budget")
            if type(amount) is not int or amount <= 0:
                raise ValueError("transfer amount must be a positive integer")
            if self._active or self._reservations:
                raise ValueError("budget transfer is permitted only at an idle evaluation boundary")
            if amount > self.stage_limits[source] - self.spent[source] - self.reserved[source]:
                raise ValueError("transfer exceeds unspent stage budget")
            self.stage_limits[source] -= amount
            self.stage_limits[target] += amount

    def close_stage(self, stage_id):
        with self._lock:
            if stage_id not in self.stage_limits:
                raise ValueError("unknown stage")
            if self.reserved[stage_id] or stage_id in self._active.values():
                raise ValueError("cannot close a stage with reserved or active calls")
            self._closed_stages.add(stage_id)

    def commit_action(self, expected, limits, closed_stages, commit):
        """One idle-boundary commit under the same lock as reserve/start.

        commit only swaps prevalidated in-memory executor state; I/O follows the lock.
        """
        with self._lock:
            if self.snapshot() != expected:
                raise ValueError("stale budget snapshot")
            if self._active or self._reservations:
                raise ValueError("actions require an idle evaluation boundary")
            if (set(limits) != set(self.stage_limits) or sum(limits.values()) != self.total or
                limits["verify"] != self.stage_limits["verify"] or
                any(type(value) is not int or value < self.spent[key] for key, value in limits.items())):
                raise ValueError("invalid action stage budget allocation")
            if any(limits[key] != self.stage_limits[key] for key in self._closed_stages):
                raise ValueError("cannot modify a closed stage budget")
            if not self._closed_stages <= set(closed_stages) <= set(limits):
                raise ValueError("action cannot reopen closed stages")
            commit()
            self.stage_limits = dict(limits)
            self._closed_stages = set(closed_stages)

    def snapshot(self):
        with self._lock:
            spent = sum(self.spent.values())
            reserved = sum(self.reserved.values())
            available = self.total - spent - reserved
            if min(spent, reserved, available) < 0 or spent + reserved + available != self.total:
                raise RuntimeError("candidate budget invariant violated")
            return {"unit": "candidate_evaluations", "total": self.total,
                    "spent": spent, "reserved": reserved, "available": available,
                    "stage_limits": dict(self.stage_limits), "stage_spent": dict(self.spent),
                    "stage_reserved": dict(self.reserved), "mapper_invocations": self.mapper_calls,
                    "model_invocations": self.model_calls, "active_calls": len(self._active),
                    "unknown_tool_cost_calls": self.unknown_cost_calls}


def _execution_boundary(method):
    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        if not self._execution_lock.acquire(blocking=False):
            raise ValueError("executor is busy; wait for an evaluation boundary")
        try:
            return method(self, *args, **kwargs)
        finally:
            self._execution_lock.release()
    return wrapped


class WorkflowExecutor:
    """Executes validated evaluator calls under the frozen WorkflowSpec budget."""
    def __init__(self, workflow, experiment, design_space, on_event=None):
        validate_workflow(workflow, experiment)
        self.workflow = copy.deepcopy(workflow)
        self.experiment = experiment
        self.design_space = design_space
        self.ledger = BudgetLedger(workflow)
        self.stage_status = {s["stage_id"]: "pending" for s in workflow["stages"]}
        self.search_records = []
        self.on_event = on_event
        self._execution_lock = threading.RLock()
        self.action_settings = None
        self.action_history = []
        self.action_ids = set()
        self.last_change_at = {}
        self.last_transfer_at = {}
        self.proposers = {}
        self.initial_design = ()
        self.search_stopped = False

    @property
    def incumbent(self):
        good = [r for r in self.search_records if r["status"] == "completed"]
        return copy.deepcopy(min(good, key=lambda r: r["metrics"]["edp_uj_cycle"])) if good else None

    @_execution_boundary
    def configure_actions(self, settings):
        from .rsi_controller import controller_settings
        settings = controller_settings({"rsi_controller": settings})
        if self.workflow["schema_version"] != "1.1":
            raise ValueError("finite actions require WorkflowSpec v1.1")
        if self.action_settings is not None and self.action_settings != settings:
            raise ValueError("controller settings are frozen for this executor")
        self.action_settings = copy.deepcopy(settings)

    @_execution_boundary
    def apply_action(self, action, context, policy_version="finite-rules.v1"):
        from .executor_actions import apply_action
        return apply_action(self, action, context, policy_version)

    @_execution_boundary
    def propose(self, stage_id):
        from .executor_actions import propose
        return propose(self, stage_id)

    @_execution_boundary
    def next_search_stage(self):
        """Resolve from live revisions/status; no captured stage budgets in the run loop."""
        if self.search_stopped:
            return None
        for stage in self.workflow["stages"][:-1]:
            stage_id = stage["stage_id"]
            status = self.stage_status[stage_id]
            if status not in {"pending", "running"}:
                continue
            if self.ledger.spent[stage_id] >= self.ledger.stage_limits[stage_id]:
                if status == "pending":
                    self.skip_stage(stage_id)
                else:
                    self.complete_stage(stage_id)
                continue
            self.start_stage(stage_id)
            return stage_id
        return None

    def emit(self, event_type, **fields):
        if self.on_event:
            self.on_event({"type": event_type, "at": now(),
                           "workflow_revision": self.workflow["workflow_revision"],
                           "budget": self.ledger.snapshot(), "stage_status": dict(self.stage_status), **fields})

    @_execution_boundary
    def start_stage(self, stage_id):
        if stage_id not in self.stage_status:
            raise ValueError(f"unknown workflow stage: {stage_id}")
        if self.stage_status[stage_id] != "pending":
            if self.stage_status[stage_id] == "running":
                return
            raise ValueError(f"stage is not pending: {stage_id}")
        stages = self.workflow["stages"]
        index = next(i for i, stage in enumerate(stages) if stage["stage_id"] == stage_id)
        for previous in stages[:index]:
            if self.stage_status[previous["stage_id"]] not in {"completed", "skipped", "stopped"}:
                raise ValueError("workflow stages must start in declared order")
        self.stage_status[stage_id] = "running"
        self.emit("stage_started", stage_id=stage_id)

    @_execution_boundary
    def complete_stage(self, stage_id):
        if self.stage_status.get(stage_id) != "running":
            raise ValueError("only a running stage can complete")
        self.ledger.close_stage(stage_id)
        self.stage_status[stage_id] = "completed"
        self.emit("stage_completed", stage_id=stage_id)

    @_execution_boundary
    def skip_stage(self, stage_id):
        if self.stage_status.get(stage_id) not in {"pending", "ready"}:
            raise ValueError("only a pending stage can be skipped")
        self.ledger.close_stage(stage_id)
        self.stage_status[stage_id] = "skipped"
        self.emit("stage_skipped", stage_id=stage_id)

    @_execution_boundary
    def stop_stage(self, stage_id):
        if self.workflow["schema_version"] != "1.1":
            raise ValueError("stop_stage requires a finite-action workflow")
        if self.stage_status.get(stage_id) != "running" or self.ledger.snapshot()["active_calls"]:
            raise ValueError("only an idle running stage can stop")
        self.ledger.close_stage(stage_id)
        self.stage_status[stage_id] = "stopped"
        self.emit("stage_stopped", stage_id=stage_id)

    @_execution_boundary
    def terminate(self, status="failed"):
        if status not in {"failed", "cancelled"}:
            raise ValueError("unsupported terminal stage status")
        for stage_id in self.stage_status:
            if self.stage_status[stage_id] == "running":
                self.ledger.close_stage(stage_id)
                self.stage_status[stage_id] = status
                self.emit("stage_terminated", stage_id=stage_id)
            elif self.stage_status[stage_id] == "pending":
                self.skip_stage(stage_id)

    @_execution_boundary
    def evaluate(self, task, stage_id, evaluator, candidate, directory, remaining_seconds,
                 experiment_id, chosen_rows=None):
        validate_workflow(self.workflow, self.experiment)
        if self.ledger.stage_limits != {s["stage_id"]: s["budget"]["candidate_evaluations"] for s in self.workflow["stages"]}:
            raise ValueError("workflow and ledger stage budgets differ")
        if (task["fingerprint"] != self.workflow["task_fingerprint"] or
            self.design_space.fingerprint != self.workflow["design_space_fingerprint"] or
            experiment_id != self.experiment["experiment_id"] or evaluator.name != self.experiment["evaluator_id"] or
            evaluator.protocol_hash != self.experiment["evaluator_protocol_hash"]):
            raise ValueError("evaluation request differs from frozen experiment")
        if not math.isfinite(remaining_seconds) or remaining_seconds <= 0:
            raise ValueError("evaluation requires a positive remaining time budget")
        stage = next(s for s in self.workflow["stages"] if s["stage_id"] == stage_id)
        if not self.design_space.valid(candidate):
            raise ValueError("WorkflowExecutor rejected an invalid candidate")
        if stage["action"] == "verify_incumbent" and chosen_rows is None:
            raise ValueError("verification stage requires saved mappings")
        if stage["action"] == "verify_incumbent" and self.workflow["schema_version"] == "1.1":
            best = self.incumbent
            if best is None or self.design_space.candidate_to_dict(candidate) != best["candidate_values"] or chosen_rows != best["rows"]:
                raise ValueError("finite-action verification must replay the measured incumbent")
        if stage["action"] == "optimize" and chosen_rows is not None:
            raise ValueError("search stage cannot replay mappings")
        if stage["action"] == "optimize" and self.search_stopped:
            raise ValueError("search was stopped by an RSI action")
        self.start_stage(stage_id)
        token = self.ledger.reserve(stage_id)
        if token is None:
            raise RuntimeError(f"workflow budget exhausted in stage {stage_id}")
        self.emit("call_reserved", stage_id=stage_id, call_id=token)
        self.ledger.start(token)
        # Persist the debit before handing off to an external evaluator.
        self.emit("call_started", stage_id=stage_id, call_id=token)
        try:
            record = evaluator.evaluate(task, candidate, directory, remaining_seconds,
                                        chosen_rows=chosen_rows, experiment_id=experiment_id)
            validate_evaluation_record(record)
            if (record["experiment_id"] != experiment_id or
                record["evaluator_id"] != evaluator.name or
                record["evaluator_protocol_hash"] != evaluator.protocol_hash or
                record["design_space_fingerprint"] != self.design_space.fingerprint or
                record["candidate_values"] != self.design_space.candidate_to_dict(candidate) or
                record["run_id"] != experiment_id or
                record["fidelity"] != ("timeloop_model_replay" if chosen_rows is not None else "timeloop_mapper_search")):
                raise ValueError("evaluation record differs from frozen request")
            for field in ("mapper_calls", "model_calls"):
                if type(record["cost"].get(field)) is not int or record["cost"][field] < 0:
                    raise ValueError("invalid tool invocation cost")
            cost_seconds = record["cost"].get("wall_seconds")
            if (isinstance(cost_seconds, bool) or not isinstance(cost_seconds, (int, float)) or
                    not math.isfinite(cost_seconds) or cost_seconds < 0):
                raise ValueError("invalid evaluator wall cost")
        except BaseException as exc:
            # Once the evaluator call has been handed off, conservatively count it as spent.
            self.ledger.finish(token)
            self.ledger.close_stage(stage_id)
            self.stage_status[stage_id] = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
            self.emit("call_error", stage_id=stage_id, call_id=token,
                      error=f"{type(exc).__name__}: {exc}")
            raise
        self.ledger.finish(token, record)
        if stage["action"] == "optimize":
            record.update(stage_id=stage_id, workflow_revision=self.workflow["workflow_revision"])
            if "epoch" in stage:
                record.update(optimizer_epoch=stage["epoch"]["index"], optimizer=stage["optimizer"]["selected_id"])
            self.search_records.append(copy.deepcopy(record))
        self.emit("call_completed", stage_id=stage_id, call_id=token, record=record)
        return record


class WorkflowStateBuilder:
    """Pure summary of the execution trace; policy decisions do not mutate source records."""
    def __init__(self, recent_window=4):
        if recent_window < 1:
            raise ValueError("recent_window must be positive")
        self.recent_window = recent_window

    def build(self, workflow, stage_status, records, ledger, remaining_seconds):
        successful = [r for r in records if r["status"] == "completed"]
        scores = [r["metrics"]["edp_uj_cycle"] for r in successful]
        recent = records[-self.recent_window:]
        recent_scores = [r["metrics"]["edp_uj_cycle"] for r in recent if r["status"] == "completed"]
        prior_records = records[:-self.recent_window]
        prior_scores = [r["metrics"]["edp_uj_cycle"] for r in prior_records if r["status"] == "completed"]
        prior_best = min(prior_scores) if prior_scores else None
        recent_best = min(recent_scores) if recent_scores else None
        improvement = ((prior_best - recent_best) / prior_best
                       if prior_best and recent_best is not None and recent_best < prior_best else 0.0)
        identifiers = [r["candidate_id"] for r in records]
        budget = ledger.snapshot()
        state = {
            "schema_version": "1.1" if workflow["schema_version"] == "1.1" else STATE_SCHEMA_VERSION,
            "workflow_id": workflow["workflow_id"],
            "workflow_revision": workflow["workflow_revision"],
            "current_stage": next((key for key, value in stage_status.items() if value == "running"), None),
            "stage_status": dict(stage_status),
            "candidate_evaluations": len(records),
            "successful_evaluations": len(successful),
            "failed_evaluations": len(records) - len(successful),
            "best_edp_uj_cycle": min(scores) if scores else None,
            "recent_relative_improvement": improvement,
            "candidate_diversity": len(set(identifiers)) / len(identifiers) if identifiers else 0.0,
            "recent_failure_rate": (sum(r["status"] != "completed" for r in recent) / len(recent) if recent else 0.0),
            "budget": budget,
            "remaining_wall_seconds": max(0.0, float(remaining_seconds)),
        }
        validate_workflow_state(state)
        return state


def validate_workflow_state(state):
    if state.get("schema_version") not in {STATE_SCHEMA_VERSION, "1.1"}:
        raise ValueError("unsupported WorkflowState schema_version")
    for key in ("candidate_evaluations", "successful_evaluations", "failed_evaluations"):
        if type(state.get(key)) is not int or state[key] < 0:
            raise ValueError(f"WorkflowState.{key} must be a non-negative integer")
    if state["successful_evaluations"] + state["failed_evaluations"] != state["candidate_evaluations"]:
        raise ValueError("WorkflowState evaluation counts do not add up")
    if not 0 <= state["recent_failure_rate"] <= 1 or not 0 <= state["candidate_diversity"] <= 1:
        raise ValueError("WorkflowState rates must be in [0,1]")
    statuses = {"pending", "running", "completed", "skipped", "failed", "cancelled"}
    if state["schema_version"] == "1.1":
        statuses.add("stopped")
    if not all(value in statuses
               for value in state["stage_status"].values()):
        raise ValueError("unsupported stage status")
    budget = state["budget"]
    if (any(type(budget[key]) is not int or budget[key] < 0 for key in ("total", "spent", "reserved", "available")) or
        budget["spent"] + budget["reserved"] + budget["available"] != budget["total"] or
        sum(budget["stage_spent"].values()) != budget["spent"] or
        sum(budget["stage_reserved"].values()) != budget["reserved"]):
        raise ValueError("invalid budget snapshot")
    return state


def replay_events(events, experiment, recent_window=4):
    """Rebuild a recorded prefix without re-running optimizers or native tools. Not job resume."""
    workflow = None
    records = []
    budget = statuses = None
    remaining = 0.0
    class LedgerView:
        def snapshot(self):
            return copy.deepcopy(budget)
    for event in events:
        kind = event["type"]
        if kind in {"workflow_created", "workflow_revision"}:
            updated = event["workflow_spec"]
            validate_workflow(updated, experiment)
            if workflow is not None and (updated["workflow_id"] != workflow["workflow_id"] or
                                        updated["parent_revision"] != workflow["workflow_revision"]):
                raise ValueError("broken workflow revision chain in events")
            workflow = copy.deepcopy(updated)
        if "budget" in event and "stage_status" in event:
            budget, statuses = event["budget"], event["stage_status"]
        if kind == "call_completed" and event["stage_id"] != "verify":
            records.append(event["record"])
        if kind == "state_snapshot":
            remaining = event["state"]["remaining_wall_seconds"]
    if workflow is None or budget is None or statuses is None:
        raise ValueError("incomplete workflow event stream")
    state = WorkflowStateBuilder(recent_window).build(workflow, statuses, records, LedgerView(), remaining)
    return {"workflow_spec": workflow, "workflow_state": state, "budget_ledger": budget}
