"""Serial finite-action RSI loop, sharing the existing evaluator and record contracts."""
import copy
import json
import pathlib
import time
import uuid

from .common import ROOT, append_json, now, sha, stable_hash, write_json
from .rsi_controller import (FiniteActionController, RuleRSIController, FixedRSIController,
                             controller_settings, make_action)
from .space import DesignSpace
from .specs import make_experiment_spec
from .workflow import WorkflowExecutor, WorkflowStateBuilder, build_rsi_workflow, workflow_fingerprint, validate_workflow
from .decision_context import ShortTermMemory, enrich_context


def default_rsi_template(maximum):
    if type(maximum) is not int or maximum < 4:
        raise ValueError("RSI needs at least three search calls and one verification call")
    search = maximum - 1
    warmup = min(2, search - 2)
    genetic = max(1, (search - warmup + 1) // 2)
    return {"schema_version": "1.0", "stages": [
        {"stage_id": "warmup", "optimizer": "random", "candidate_evaluations": warmup},
        {"stage_id": "genetic", "optimizer": "ga", "parameters": {"mutation_rate": 0.4}, "candidate_evaluations": genetic},
        {"stage_id": "bayesian", "optimizer": "bo", "parameters": {"acquisition_beta": 1.5},
         "candidate_evaluations": search - warmup - genetic}]}


def run_rsi_session(config, task, evaluator, store, runs_root, seed, template=None, policy=None, mode="rsi-rule"):
    config = copy.deepcopy(config)
    settings = controller_settings(config)
    if config.get("objective") != "edp_uj_cycle" or config["budget"]["verification_reserve"] != 1:
        raise ValueError("RSI v1 requires EDP and one reserved verification")
    maximum = config["budget"]["max_architecture_evaluations"]
    template = copy.deepcopy(template if template is not None else default_rsi_template(maximum))
    if mode not in {"rsi-rule", "rsi-fixed", "rsi-llm"}:
        raise ValueError("unsupported RSI mode")
    if mode == "rsi-fixed" and policy is not None:
        raise ValueError("matched fixed mode cannot override its policy")
    if policy is None:
        if mode == "rsi-llm":
            from .llm_rsi_policy import DeepSeekRSIPolicy
            policy = DeepSeekRSIPolicy(config)
        else:
            policy = FixedRSIController() if mode == "rsi-fixed" else RuleRSIController()
    policy_version = getattr(policy, "policy_version", f"injected:{type(policy).__name__}")
    space = DesignSpace(config)
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    experiment = make_experiment_spec(run_id, task, space.to_spec(), config, evaluator, mode, seed)
    workflow = build_rsi_workflow(run_id, task, space.to_spec(), experiment, template, mode)
    initial_design = config.get("initial_design", [])
    if initial_design:
        if (not isinstance(initial_design, list) or any(not space.valid(v) for v in initial_design) or
                len({tuple(v) for v in initial_design}) != len(initial_design) or
                workflow["stages"][0]["budget"]["candidate_evaluations"] != len(initial_design)):
            raise ValueError("initial_design must uniquely fill the first stage with valid candidates")
        workflow["initialization"] = {"strategy": "coverage_design", "prior_ref": stable_hash(initial_design)}
    schedule = config.get("decision_schedule")
    if schedule is not None and (not isinstance(schedule, list) or
            any(type(x) is not int or not len(initial_design) < x < maximum - 1 for x in schedule) or
            schedule != sorted(set(schedule))):
        raise ValueError("decision_schedule must be sorted unique post-initialization search boundaries")
    stage_seeds = config.get("optimizer_seeds", {})
    if stage_seeds and (set(stage_seeds) != {"random", "ga", "bo"} or any(type(x) is not int for x in stage_seeds.values())):
        raise ValueError("optimizer_seeds requires integer seeds for random, ga, bo")
    for stage in workflow["stages"][:-1]:
        if stage_seeds:
            stage["epoch"]["seed"] = stage_seeds[stage["optimizer"]["selected_id"]]
    workflow["fingerprint"] = workflow_fingerprint(workflow)
    validate_workflow(workflow, experiment)
    executor = WorkflowExecutor(workflow, experiment, space)
    executor.initial_design = tuple(tuple(v) for v in initial_design)
    gate = FiniteActionController(executor, settings)
    memory = ShortTermMemory()
    builder = WorkflowStateBuilder(config["controller"]["batch_size"])
    directory = pathlib.Path(runs_root).resolve() / run_id
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + config["budget"]["wall_seconds"]
    reserve_seconds = min(config["budget"]["wall_seconds"] * 0.3,
                          len(task["layers"]) * config["evaluator"]["call_timeout_seconds"] + 3)
    summary = {"run_id": run_id, "created_at": now(), "directory": str(directory), "mode": mode,
               "seed": seed, "memory_enabled": False, "task": task, "config": config,
               "run_purpose": getattr(policy, "run_purpose", "search_experiment"),
               "experiment_spec": experiment, "design_space_spec": space.to_spec(),
               "evaluator_hash": evaluator.protocol_hash, "evaluator_protocol": evaluator.protocol,
               "workflow_spec": workflow, "workflow_revisions": [], "workflow_state": None,
               "rsi_policy": {"version": policy_version, "implementation": type(policy).__name__, "settings": settings},
               "rsi_actions": [], "rsi_cost": {"policy_calls": 0, "policy_wall_seconds": 0.0,
                                              "api_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                              "action_wall_seconds": 0.0, "rejected_actions": 0,
                                              "proposal_calls": 0, "proposal_wall_seconds": 0.0},
               "implementation_hashes": {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT/"rsi_demo").glob("*.py"))},
               "memory_snapshot": [], "memory_snapshot_hash": stable_hash([]), "status": "running",
               "evaluations": [], "decisions": [], "best": None, "verification": {},
               "architecture_calls": 0, "wall_seconds": 0}
    for name, value in (("config", config), ("task_spec", task), ("design_space_spec", space.to_spec()),
                        ("experiment_spec", experiment), ("workflow_spec", workflow)):
        write_json(directory / f"{name}.json", value)
    write_json(directory / "workflow_revisions/0000.json", workflow)

    def state():
        return builder.build(executor.workflow, executor.stage_status, executor.search_records,
                             executor.ledger, deadline - time.monotonic())

    def checkpoint():
        summary["wall_seconds"] = round(time.monotonic() - started, 3)
        summary["budget_ledger"] = executor.ledger.snapshot()
        summary["architecture_calls"] = summary["budget_ledger"]["spent"]
        summary["workflow_spec"] = executor.workflow
        summary["workflow_state"] = state()
        summary["short_term_memory"] = memory.snapshot(executor.search_records)
        write_json(directory / "short_term_memory.json", summary["short_term_memory"])
        write_json(directory / "workflow_spec.json", executor.workflow)
        write_json(directory / "workflow_state.json", summary["workflow_state"])
        write_json(directory / "summary.json", summary)
        append_json(directory / "events.jsonl", {"type": "state_snapshot", "at": now(), "state": summary["workflow_state"]})

    def emit(event):
        memory.observe(event, executor.search_records)
        if event["type"] == "workflow_revision":
            summary["workflow_revisions"].append(copy.deepcopy(event))
            write_json(directory / "workflow_revisions" / f'{event["workflow_revision"]:04d}.json', event["workflow_spec"])
        elif event["type"] == "action_applied":
            summary["rsi_actions"].append({k: copy.deepcopy(v) for k, v in event.items()
                                           if k not in {"type", "at", "budget", "stage_status"}})
        append_json(directory / "events.jsonl", event)
        checkpoint()

    executor.on_event = emit
    executor.emit("workflow_created", workflow_spec=copy.deepcopy(workflow))
    number = 0
    scheduled_boundaries = set()
    stop_all = False
    try:
        while not stop_all:
            stage_id = executor.next_search_stage()
            if stage_id is None:
                break
            last_decision_at = None
            while (executor.stage_status[stage_id] == "running" and
                   executor.ledger.spent[stage_id] < executor.ledger.stage_limits[stage_id]):
                search_seconds = deadline - time.monotonic() - reserve_seconds
                if search_seconds <= 0:
                    summary["stop_reason"] = "search wall budget exhausted; preserve verification time"
                    stop_all = True
                    break
                count = sum(r.get("stage_id") == stage_id for r in summary["evaluations"])
                boundary = len(summary["evaluations"])
                decide_now = ((boundary in schedule and boundary not in scheduled_boundaries) if schedule is not None else
                              last_decision_at is None or count - last_decision_at >= settings["decision_interval"])
                effect = "continue"
                if decide_now:
                    scheduled_boundaries.add(boundary)
                    last_decision_at = count
                    for control_step in range(settings["max_control_actions_per_boundary"]):
                        # Controller sees search time only: verification wall reserve is protected.
                        observed = state()
                        context = gate.context(stage_id, summary["evaluations"], observed, space,
                                               deadline - time.monotonic() - reserve_seconds)
                        context["controller_cost"] = copy.deepcopy(summary["rsi_cost"])
                        enrich_context(context, executor, space, task, evaluator, memory)
                        number += 1
                        policy_started = time.monotonic()
                        policy_error = None
                        try:
                            request = policy.decide(copy.deepcopy(context), number)
                        except Exception as exc:
                            policy_error = f"{type(exc).__name__}: policy unavailable"
                            request = make_action(executor.workflow, observed, number, reason="Policy failed; continue the validated plan.")
                        summary["rsi_cost"]["policy_calls"] += 1
                        summary["rsi_cost"]["policy_wall_seconds"] += time.monotonic() - policy_started
                        call = getattr(policy, "last_call", None)
                        if isinstance(call, dict) and call.get("number") == number:
                            policy_input = getattr(policy, "last_observation", None)
                            if policy_input is not None:
                                write_json(directory / "policy_inputs" / f"{number:04d}.json", policy_input)
                                call["input_snapshot_ref"] = f"policy_inputs/{number:04d}.json"
                                call["input_snapshot_sha256"] = stable_hash(policy_input)
                            summary["rsi_cost"]["api_calls"] += int(call.get("api_attempted", False))
                            for field in ("prompt_tokens", "completion_tokens"):
                                summary["rsi_cost"][field] += call.get(field) or 0
                            executor.emit("policy_call", **call)
                        try:
                            serial_request = json.loads(json.dumps(request, allow_nan=False))
                        except (ValueError, TypeError):
                            serial_request = {"unserializable_action": True}
                        executor.emit("action_proposed", request=serial_request, context=context,
                                      policy_error=policy_error, policy_version=policy_version)
                        apply_started = time.monotonic()
                        try:
                            outcome = executor.apply_action(request, context, policy_version)
                        except (ValueError, TypeError, KeyError) as exc:
                            summary["rsi_cost"]["rejected_actions"] += 1
                            executor.emit("action_rejected", request=serial_request, error=f"{type(exc).__name__}: {exc}",
                                          stage_id=stage_id, policy_version=policy_version)
                            # A single deterministic fallback. Do not poll an invalid policy indefinitely.
                            number += 1
                            fallback = make_action(executor.workflow, observed, number, reason="Rejected action; continue the validated plan.")
                            outcome = executor.apply_action(fallback, context, "validation-fallback.v1")
                            if summary["rsi_cost"]["rejected_actions"] >= settings["max_rejections"]:
                                policy = RuleRSIController()
                                policy_version = policy.policy_version
                                executor.emit("policy_fallback", reason="rejection limit reached", policy_version=policy_version)
                        summary["rsi_cost"]["action_wall_seconds"] += time.monotonic() - apply_started
                        effect = outcome["effect"]
                        if effect in {"stop", "switch"} or outcome["action"]["action"] != "reallocate":
                            break
                    if effect in {"stop", "switch"}:
                        stop_all = effect == "stop"
                        summary["stop_reason"] = f"RSI {effect}: {outcome['action']['reason']}"
                        break
                if executor.ledger.spent[stage_id] >= executor.ledger.stage_limits[stage_id]:
                    break
                remaining = deadline - time.monotonic() - reserve_seconds
                if remaining <= 0:
                    stop_all = True
                    summary["stop_reason"] = "controller consumed remaining search wall budget"
                    break
                proposal_started = time.monotonic()
                candidate, proposal = executor.propose(stage_id)
                proposal_seconds = time.monotonic() - proposal_started
                summary["rsi_cost"]["proposal_calls"] += 1
                summary["rsi_cost"]["proposal_wall_seconds"] += proposal_seconds
                if candidate is None:
                    stop_all = True
                    summary["stop_reason"] = "design space exhausted"
                    break
                stage = next(s for s in executor.workflow["stages"] if s["stage_id"] == stage_id)
                decision = {"index": len(summary["evaluations"]), "optimizer": stage["optimizer"]["selected_id"],
                            "stage_id": stage_id, "optimizer_epoch": stage["epoch"]["index"],
                            "workflow_revision": executor.workflow["workflow_revision"], "candidate": list(candidate),
                            "proposal": proposal, "proposal_wall_seconds": proposal_seconds,
                            "reason": "Execute the current validated RSI workflow.", "at": now()}
                summary["decisions"].append(decision)
                executor.emit("decision", **decision)
                remaining = deadline - time.monotonic() - reserve_seconds
                if remaining <= 0:
                    decision["execution_status"] = "not_started"
                    executor.emit("decision_not_started", index=decision["index"], reason="proposal consumed remaining search wall budget")
                    stop_all = True
                    summary["stop_reason"] = "proposal consumed remaining search wall budget"
                    break
                record = executor.evaluate(task, stage_id, evaluator, candidate,
                                           directory / f'eval_{decision["index"]:03d}', remaining, run_id)
                record.update({key: decision[key] for key in ("index", "optimizer", "stage_id", "optimizer_epoch", "workflow_revision")})
                summary["evaluations"].append(record)
                if record["status"] == "completed" and (summary["best"] is None or
                        record["metrics"]["edp_uj_cycle"] < summary["best"]["metrics"]["edp_uj_cycle"]):
                    summary["best"] = record
                record["incumbent_edp_uj_cycle"] = summary["best"]["metrics"]["edp_uj_cycle"] if summary["best"] else None
                executor.emit("evaluation", **record)
                print(f'{run_id} {mode}: {len(summary["evaluations"])}/{maximum-1} {stage_id} {decision["optimizer"]} {record["status"]}', flush=True)
            if executor.stage_status[stage_id] == "running":
                executor.complete_stage(stage_id)
        for pending in list(executor.stage_status):
            if pending != "verify" and executor.stage_status[pending] == "pending":
                executor.skip_stage(pending)
        best = summary["best"]
        remaining = deadline - time.monotonic()
        if best and remaining > 0:
            verification = executor.evaluate(task, "verify", evaluator, best["candidate"], directory / "verification",
                                               remaining, run_id, chosen_rows=best["rows"])
            executor.complete_stage("verify")
            error = (abs(verification["metrics"]["edp_uj_cycle"] / best["metrics"]["edp_uj_cycle"] - 1)
                     if verification.get("metrics") else None)
            summary["verification"] = {"evaluation": verification, "relative_error": error,
                                       "matched": error is not None and error <= 0.001, "tolerance": 0.001,
                                       "kind": "timeloop-model replay of saved mapping"}
            executor.emit("verification", **summary["verification"])
        else:
            executor.skip_stage("verify")
        summary["status"] = "completed_verified" if summary["verification"].get("matched") else "unverified" if best else "no_valid_candidate"
        summary.setdefault("stop_reason", "declared search stages completed")
        # Observed association over the next decision_interval evaluations, never a causal reward.
        for action in summary["rsi_actions"]:
            start = action["candidate_evaluations_at_action"]
            rows = summary["evaluations"][start:start + settings["decision_interval"]]
            before = min((r["metrics"]["edp_uj_cycle"] for r in summary["evaluations"][:start]
                          if r["status"] == "completed"), default=None)
            window_best = min((r["metrics"]["edp_uj_cycle"] for r in rows if r["status"] == "completed"), default=None)
            after = min(x for x in (before, window_best) if x is not None) if before is not None or window_best is not None else None
            action["followup_observation"] = {"window": settings["decision_interval"], "actual_evaluations": len(rows),
                "successful_evaluations": sum(r["status"] == "completed" for r in rows),
                "best_edp_uj_cycle": window_best, "incumbent_before": before, "incumbent_after": after,
                "relative_improvement": max(0, (before-after)/before) if before is not None and after is not None else None,
                "mapper_calls": sum(r["cost"]["mapper_calls"] for r in rows),
                "model_calls": sum(r["cost"]["model_calls"] for r in rows),
                "evaluation_wall_seconds": sum(r["cost"]["wall_seconds"] for r in rows),
                "interpretation": "within-path observation; actions/windows can overlap, not causal benefit"}
            executor.emit("action_followup", action_id=action["action"]["action_id"],
                          observation=action["followup_observation"])
        summary["lesson"] = store.remember(summary)
    except BaseException as exc:
        summary.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                       error=f"{type(exc).__name__}: {exc}")
        executor.terminate("cancelled" if isinstance(exc, KeyboardInterrupt) else "failed")
        raise
    finally:
        checkpoint()
    return summary
