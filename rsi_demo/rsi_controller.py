"""Finite actions: policy proposes, planner validates, executor owns all mutations."""
import copy
import math

from .common import stable_hash
from .workflow import RSI_ACTIONS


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
    """Build policy context; retain compatibility facades for executor-owned operations."""
    def __init__(self, executor, settings):
        self.executor = executor
        executor.configure_actions(settings)
        self.settings = executor.action_settings
        self.applied = executor.action_history
        self.last_change_at = executor.last_change_at
        self.last_transfer_at = executor.last_transfer_at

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
                   "action_sequence": len(self.executor.action_history),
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

    def apply(self, action, context, policy_version=POLICY_VERSION):
        return self.executor.apply_action(action, context, policy_version)

    def propose(self, stage_id, records=None, incumbent=None):
        # Compatibility facade: the executor owns measured history and proposal state.
        return self.executor.propose(stage_id)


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
