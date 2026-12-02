"""Finite actions: policy proposes, planner validates, executor owns all mutations."""
import copy
import math

from .common import now, stable_hash
from .optimizers import Proposers
from .workflow import RSI_ACTIONS, validate_workflow, workflow_fingerprint


POLICY_VERSION = "finite-rules.v1"
DEFAULTS = {"decision_interval": 2, "min_stage_evaluations": 2, "stagnation_window": 4,
            "min_relative_improvement": 0.01, "failure_threshold": 0.5,
            "cooldown_evaluations": 2, "max_reinitializations_per_stage": 1,
            "max_control_actions_per_boundary": 2, "max_rejections": 3}
PAYLOAD_FIELDS = {"continue": set(), "modify": {"parameters"},
                  "reinitialize": {"strategy", "initial_candidates"},
                  "switch": {"target_stage"}, "reallocate": {"source_stage", "target_stage", "amount"},
                  "stop": set()}


def controller_settings(config):
    supplied = config.get("rsi_controller", {})
    if not isinstance(supplied, dict) or set(supplied) - set(DEFAULTS):
        raise ValueError("unsupported RSI controller settings")
    settings = {**DEFAULTS, **supplied}
    for key in set(DEFAULTS) - {"min_relative_improvement", "failure_threshold"}:
        if type(settings[key]) is not int or settings[key] < (0 if key == "max_reinitializations_per_stage" else 1):
            raise ValueError(f"invalid RSI controller setting: {key}")
    for key in ("min_relative_improvement", "failure_threshold"):
        value = settings[key]
        if type(value) not in {int, float} or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"invalid RSI controller setting: {key}")
    return settings


def make_action(workflow, state, number, action="continue", payload=None, reason="continue current plan"):
    return {"schema_version": "1.0", "action_id": f"action-{number}",
            "based_on_revision": workflow["workflow_revision"], "state_fingerprint": stable_hash(state),
            "action": action, "payload": payload or {}, "reason": reason,
            "expected_risk": "Outcome is uncertain; keep all measured evidence."}


def validate_action(action):
    fields = {"schema_version", "action_id", "based_on_revision", "state_fingerprint", "action", "payload",
              "reason", "expected_risk"}
    if not isinstance(action, dict) or set(action) != fields or action["schema_version"] != "1.0":
        raise ValueError("invalid RSI action envelope")
    if type(action["based_on_revision"]) is not int or action["based_on_revision"] < 0:
        raise ValueError("invalid action revision")
    for key in ("action_id", "reason", "expected_risk", "state_fingerprint"):
        if not isinstance(action[key], str) or not action[key].strip() or not 0 < len(action[key]) <= 2000:
            raise ValueError(f"invalid action {key}")
    if len(action["state_fingerprint"]) != 64 or any(c not in "0123456789abcdef" for c in action["state_fingerprint"]):
        raise ValueError("state_fingerprint must be a sha256 digest")
    kind = action["action"]
    if not isinstance(kind, str) or kind not in RSI_ACTIONS or not isinstance(action["payload"], dict):
        raise ValueError("unregistered RSI action")
    payload = action["payload"]
    if set(payload) != PAYLOAD_FIELDS[kind]:
        raise ValueError("action payload does not match action type")
    if kind == "modify" and (not isinstance(payload["parameters"], dict) or not payload["parameters"]):
        raise ValueError("modify requires parameters")
    if kind == "reinitialize":
        if (payload["strategy"] not in {"global_random", "incumbent_neighbors"} or
            type(payload["initial_candidates"]) is not int or not 1 <= payload["initial_candidates"] <= 3):
            raise ValueError("invalid initialization strategy or batch size")
    if kind == "reallocate" and (type(payload["amount"]) is not int or payload["amount"] < 1):
        raise ValueError("invalid budget transfer amount")
    for key in {"source_stage", "target_stage"} & set(payload):
        if not isinstance(payload[key], str):
            raise ValueError("stage references must be strings")
    return action


class FiniteActionController:
    """Runtime action gate; the policy cannot access evaluator or mutate shared history."""
    def __init__(self, executor, settings):
        self.executor = executor
        self.settings = settings
        self.applied = []
        self.rejected = []
        self.last_change_at = {}
        self.last_transfer_at = {}
        self.proposers = {}
        self.seen_action_ids = set()

    def context(self, stage_id, records, state, space, search_remaining_seconds=None):
        workflow = self.executor.workflow
        stages = workflow["stages"][:-1]
        index = next(i for i, s in enumerate(stages) if s["stage_id"] == stage_id)
        stage = stages[index]
        rows = [r for r in records if r.get("stage_id") == stage_id]
        good = [r for r in rows if r["status"] == "completed"]
        window = self.settings["stagnation_window"]
        recent = rows[-window:]
        old = rows[:-window]
        old_best = min((r["metrics"]["edp_uj_cycle"] for r in old if r["status"] == "completed"), default=None)
        best = min((r["metrics"]["edp_uj_cycle"] for r in good), default=None)
        progress = (max(0.0, (old_best - best) / old_best) if old_best and best else None)
        next_stage = stages[index+1]["stage_id"] if index+1 < len(stages) else None
        costs = [r["wall_seconds"] for r in records[-4:] if r.get("wall_seconds", 0) > 0]
        remaining = state["budget"]["stage_limits"][stage_id] - state["budget"]["stage_spent"][stage_id]
        incumbent = min((r for r in records if r["status"] == "completed"),
                        key=lambda r: r["metrics"]["edp_uj_cycle"], default=None)
        available = [x for x in space.candidates if tuple(x) not in {tuple(r["candidate"]) for r in records}]
        # Locality is measured in normalized log coordinates, unlike the old uniqueness ratio.
        coordinates = [space.encode(r["candidate"]) for r in recent]
        spread = (sum(max(v)-min(v) for v in zip(*coordinates)) / len(space.axes) if len(coordinates) >= 2 else 0.0)
        context = {"workflow_spec": copy.deepcopy(workflow), "workflow_state": copy.deepcopy(state),
                   "stage_id": stage_id, "next_stage": next_stage, "stage_evaluations": len(rows),
                   "stage_successes": len(good), "stage_remaining": remaining,
                   "stage_recent_failure_rate": sum(r["status"] != "completed" for r in recent)/len(recent) if recent else 0.0,
                   "stage_relative_improvement": progress,
                   "stage_stagnant": len(rows) >= window + 1 and progress is not None and progress < self.settings["min_relative_improvement"],
                   "recent_coordinate_spread": spread, "unseen_candidates": len(available),
                   "incumbent": copy.deepcopy(incumbent),
                   "estimated_evaluation_seconds": sum(costs)/len(costs) if costs else None,
                   "remaining_search_wall_seconds": max(0, state["remaining_wall_seconds"] if search_remaining_seconds is None else search_remaining_seconds),
                   "evaluations_since_change": len(rows) - self.last_change_at.get(stage_id, 0),
                   "reinitializations": stage["epoch"]["index"], "settings": dict(self.settings)}
        context["allowed_actions"] = ["continue", "stop"]
        if len(rows) >= self.settings["min_stage_evaluations"] and context["evaluations_since_change"] >= self.settings["cooldown_evaluations"]:
            if stage["optimizer"]["selected_id"] in {"ga", "bo"}:
                context["allowed_actions"].append("modify")
            if context["reinitializations"] < self.settings["max_reinitializations_per_stage"]:
                context["allowed_actions"].append("reinitialize")
            if next_stage:
                context["allowed_actions"].append("switch")
            if (len([s for s in stages if self.executor.stage_status[s["stage_id"]] in {"running", "pending"}]) > 1 and
                    self.last_transfer_at.get(stage_id) != len(rows)):
                context["allowed_actions"].append("reallocate")
        return context

    def apply(self, action, context):
        """Validate completely before mutating. Only the serial evaluation boundary may call this."""
        validate_action(action)
        executor = self.executor
        original = executor.workflow
        if action["action_id"] in self.seen_action_ids:
            raise ValueError("duplicate action_id")
        if (action["based_on_revision"] != original["workflow_revision"] or
            context["workflow_state"]["workflow_revision"] != original["workflow_revision"] or
            action["state_fingerprint"] != stable_hash(context["workflow_state"])):
            raise ValueError("stale RSI action")
        if context["workflow_state"]["budget"] != executor.ledger.snapshot():
            raise ValueError("stale budget snapshot")
        if action["action"] not in context["allowed_actions"]:
            raise ValueError("action blocked by warmup, cooldown or stage constraints")
        if executor.ledger.snapshot()["active_calls"] or executor.ledger.snapshot()["reserved"]:
            raise ValueError("actions require an idle evaluation boundary")
        stage_id = context["stage_id"]
        if executor.stage_status.get(stage_id) != "running":
            raise ValueError("actions require a running search stage")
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
        if kind != "continue":
            updated["parent_revision"] = original["workflow_revision"]
            updated["workflow_revision"] += 1
            updated["fingerprint"] = workflow_fingerprint(updated)
            validate_workflow(updated, executor.experiment)
            if kind == "reallocate":
                executor.ledger.reallocate(payload["source_stage"], payload["target_stage"], payload["amount"])
            executor.workflow = updated
            revision_event = {"type": "workflow_revision", "at": now(), "workflow_id": updated["workflow_id"],
                              "parent_revision": updated["parent_revision"], "workflow_revision": updated["workflow_revision"],
                              "decision_event_id": action["action_id"], "workflow_spec": copy.deepcopy(updated),
                              "patch": {"action": kind, "payload": copy.deepcopy(payload)},
                              "reason": action["reason"], "evidence": copy.deepcopy(context), "policy_version": POLICY_VERSION}
            if kind == "reallocate":
                self.last_transfer_at[stage_id] = context["stage_evaluations"]
            else:
                self.last_change_at[stage_id] = context["stage_evaluations"]
        self.seen_action_ids.add(action["action_id"])
        outcome = {"action": copy.deepcopy(action), "effect": effect, "revision_event": revision_event,
                   "workflow_revision": executor.workflow["workflow_revision"], "stage_id": stage_id,
                   "candidate_evaluations_at_action": context["workflow_state"]["candidate_evaluations"]}
        self.applied.append(outcome)
        return outcome

    def propose(self, stage_id, records, incumbent):
        stage = next(s for s in self.executor.workflow["stages"] if s["stage_id"] == stage_id)
        epoch = stage["epoch"]
        key = (stage_id, epoch["index"])
        if key not in self.proposers:
            self.proposers[key] = Proposers(self.executor.design_space, epoch["seed"])
        proposer = self.proposers[key]
        epoch_rows = [r for r in records if r.get("stage_id") == stage_id and r.get("optimizer_epoch") == epoch["index"]]
        if len(epoch_rows) < epoch["initial_candidates"]:
            seen = {tuple(r["candidate"]) for r in records}
            available = [c for c in self.executor.design_space.candidates if c not in seen]
            if not available:
                return None, {"method": "initialization", "exhausted": True}
            if epoch["initialization"] == "incumbent_neighbors":
                center = self.executor.design_space.encode(incumbent["candidate"])
                available.sort(key=lambda c: sum((x-y)**2 for x, y in zip(self.executor.design_space.encode(c), center)))
                available = available[:max(1, math.ceil(len(available) * 0.25))]
            return proposer.rng.choice(available), {"method": "initialization", "strategy": epoch["initialization"],
                                                   "optimizer_epoch": epoch["index"]}
        optimizer = stage["optimizer"]
        return proposer.ask(optimizer["selected_id"], records, optimizer["parameters"].get("mutation_rate", 0.4),
                            optimizer["parameters"].get("acquisition_beta", 1.5))


class RuleRSIController:
    """Interpretable baseline; thresholds are experiment configuration, not learned knowledge."""
    policy_version = POLICY_VERSION
    def decide(self, context, number):
        workflow, state = context["workflow_spec"], context["workflow_state"]
        stage_id = context["stage_id"]
        stage = next(s for s in workflow["stages"] if s["stage_id"] == stage_id)
        allowed = context["allowed_actions"]
        kind, payload, reason = "continue", {}, "Keep the declared plan until sufficient stage evidence is available."
        cost = context["estimated_evaluation_seconds"]
        if context["unseen_candidates"] == 0:
            kind, reason = "stop", "All feasible candidates have been observed."
        elif cost and context["remaining_search_wall_seconds"] < cost:
            kind, reason = "stop", "Estimated time is insufficient for another search evaluation; preserve verification."
        elif context["stage_recent_failure_rate"] >= context["settings"]["failure_threshold"]:
            if "reinitialize" in allowed and context["stage_remaining"] >= 1:
                kind, payload = "reinitialize", {"strategy": "global_random", "initial_candidates": min(2, context["stage_remaining"])}
                reason = "Recent stage failure rate is high; start a bounded global exploration epoch."
            elif "switch" in allowed:
                kind, payload, reason = "switch", {"target_stage": context["next_stage"]}, "High failure rate persists; advance to the next registered stage."
        elif context["stage_stagnant"]:
            if "switch" in allowed:
                kind, payload, reason = "switch", {"target_stage": context["next_stage"]}, "Stage progress is below threshold over the configured window."
            elif "reinitialize" in allowed:
                kind, payload, reason = "reinitialize", {"strategy": "global_random", "initial_candidates": min(2, context["stage_remaining"])}, "Final search stage has stagnated; try one bounded restart."
        elif "modify" in allowed:
            method = stage["optimizer"]["selected_id"]
            parameters = stage["optimizer"]["parameters"]
            if method == "ga" and context["stage_successes"] >= 2 and parameters.get("mutation_rate", 0.4) != 0.25:
                kind, payload, reason = "modify", {"parameters": {"mutation_rate": 0.25}}, "At least two feasible stage evaluations; lower GA mutation for local exploitation."
        # A promising current stage may borrow one unused call from the next stage.
        progress = context["stage_relative_improvement"]
        if (kind == "continue" and "reallocate" in allowed and context["next_stage"] and
            progress is not None and progress >= context["settings"]["min_relative_improvement"]):
            next_id = context["next_stage"]
            if state["budget"]["stage_limits"][next_id] - state["budget"]["stage_spent"][next_id] > 1:
                kind, payload, reason = "reallocate", {"source_stage": next_id, "target_stage": stage_id, "amount": 1}, "Current stage still improves; transfer one unused future call while keeping the next stage viable."
        return make_action(workflow, state, number, kind, payload, reason)


class FixedRSIController:
    """Matched baseline: identical runtime, stage seeds, history and costs, with no adaptations."""
    policy_version = "fixed-plan.v1"

    def decide(self, context, number):
        return make_action(context["workflow_spec"], context["workflow_state"], number,
                           reason="Matched fixed-plan baseline: keep declared stages and parameters.")
