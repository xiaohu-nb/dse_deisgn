import copy
import pathlib
import time
import uuid

from .common import ROOT, append_json, now, sha, stable_hash, write_json
from .contracts import Evaluator
from .llm_controller import DeepSeekSelector
from .optimizers import Proposers
from .space import DesignSpace
from .specs import make_experiment_spec
from .workflow import WorkflowExecutor, WorkflowStateBuilder, build_workflow, revise_workflow


def choose_action(mode, history, config, remaining):
    good = [r for r in history if r["status"] == "completed"]
    state = {"attempted": len(history), "successful": len(good), "remaining_seconds": round(remaining, 3)}
    if len(history) < 2:
        return {"optimizer": "random", "reason": "共同的随机探测阶段：收集两次初始观测", "state": state}
    if mode != "adaptive":
        return {"optimizer": mode, "reason": "固定方法对照（共享两次随机预热）", "state": state}
    batch = config["controller"]["batch_size"]
    recent = history[-batch:]
    failure_rate = sum(r["status"] != "completed" for r in recent) / len(recent)
    state["recent_failure_rate"] = failure_rate
    if failure_rate >= config["controller"]["failure_threshold"]:
        return {"optimizer": "random", "reason": "近期失败率高：恢复全局探索，避免围绕不可行区域扩展", "state": state}
    observed_costs = [r["wall_seconds"] for r in recent if r.get("wall_seconds", 0) > 0]
    if observed_costs:
        estimated_calls_left = remaining / (sum(observed_costs) / len(observed_costs))
        state["estimated_calls_left_by_wall_budget"] = round(estimated_calls_left, 2)
        if len(good) >= 2 and estimated_calls_left <= 2:
            return {"optimizer": "ga", "mutation_rate": 0.25,
                    "reason": "墙钟预算预计只容纳少量评估：围绕已知可行区域做低开销提案", "state": state}
    if len(good) < 4:
        return {"optimizer": "ga", "mutation_rate": 0.5,
                "reason": "已有可行解但代理模型数据少：精英交叉与变异", "state": state}
    if len(history) < 6:
        return {"optimizer": "bo", "reason": "已有四个有效观测：建立代理模型并探索不确定区域", "state": state}
    old = [r["metrics"]["edp_uj_cycle"] for r in history[:-batch] if r["status"] == "completed"]
    previous = min(old) if old else None
    best = min(r["metrics"]["edp_uj_cycle"] for r in good)
    improvement = (previous - best) / previous if previous else 0
    state["recent_relative_improvement"] = improvement
    if improvement >= config["controller"]["min_relative_improvement"]:
        return {"optimizer": "ga", "mutation_rate": 0.25,
                "reason": "最近一批改善明显：降低变异率，开发已发现的优良区域", "state": state}
    return {"optimizer": "bo", "reason": "近期停滞：使用代理模型的不确定性引导探索", "state": state}


def run_session(config, task, evaluator: Evaluator, store, runs_root, mode="adaptive", seed=3, use_memory=False,
                workflow_template=None, rsi_policy=None):
    if mode in {"rsi-rule", "rsi-fixed", "rsi-llm"}:
        if use_memory:
            raise ValueError("finite-action RSI v1 does not use cross-run memory")
        from .rsi_runtime import run_rsi_session
        return run_rsi_session(config, task, evaluator, store, runs_root, seed, workflow_template, rsi_policy, mode)
    if rsi_policy is not None:
        raise ValueError("rsi_policy requires rsi-rule mode")
    if workflow_template is not None:
        mode = "workflow"
    if mode not in {"adaptive", "llm", "random", "ga", "bo", "workflow"}:
        raise ValueError("unsupported controller mode")
    if use_memory and mode != "adaptive":
        raise ValueError("memory is an explicit adaptive treatment")
    config = copy.deepcopy(config)
    if config.get("objective") != "edp_uj_cycle":
        raise ValueError("only edp_uj_cycle is implemented")
    budget = config["budget"]
    maximum = int(budget["max_architecture_evaluations"])
    if maximum < 2 or budget["verification_reserve"] != 1 or budget["wall_seconds"] <= 0:
        raise ValueError("need >=2 calls, positive time, and exactly one reserved verification")
    if config["controller"]["batch_size"] < 1:
        raise ValueError("batch_size must be positive")
    space = DesignSpace(config)
    proposer = Proposers(space, seed)
    selector = DeepSeekSelector(config) if mode == "llm" else None
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    directory = pathlib.Path(runs_root).resolve() / run_id
    experiment = make_experiment_spec(run_id, task, space.to_spec(), config, evaluator, mode, seed)
    retrieved = store.retrieve(task, evaluator.protocol_hash, space) if use_memory else []
    initialization = ({"strategy": "historical_prior", "prior_ref": retrieved[0]["id"]}
                      if retrieved else {"strategy": "random", "prior_ref": None})
    workflow = build_workflow(run_id, task, space.to_spec(), experiment, mode, initialization, workflow_template)
    directory.mkdir(parents=True, exist_ok=False)
    executor = WorkflowExecutor(workflow, experiment, space)
    state_builder = WorkflowStateBuilder(config["controller"]["batch_size"])
    summary = {"run_id": run_id, "created_at": now(), "directory": str(directory), "mode": mode,
               "seed": seed, "memory_enabled": use_memory, "task": task, "config": config,
               "evaluator_hash": evaluator.protocol_hash, "evaluator_protocol": evaluator.protocol,
               "experiment_spec": experiment,
               "design_space_spec": space.to_spec(),
               "workflow_spec": workflow,
               "workflow_revisions": [],
               "workflow_state": None,
               "budget_ledger": executor.ledger.snapshot(),
               "implementation_hashes": {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "rsi_demo").glob("*.py"))},
               "memory_snapshot": retrieved, "memory_snapshot_hash": stable_hash(retrieved),
               "status": "running", "evaluations": [], "decisions": [], "best": None,
               "verification": {}, "architecture_calls": 0, "wall_seconds": 0}
    write_json(directory / "config.json", config)
    write_json(directory / "task_spec.json", task)
    write_json(directory / "design_space_spec.json", space.to_spec())
    write_json(directory / "experiment_spec.json", experiment)
    write_json(directory / "workflow_spec.json", workflow)
    write_json(directory / "workflow_revisions/0000.json", workflow)
    append_json(directory / "events.jsonl", {"type": "workflow_created", "at": now(),
                "workflow_spec": workflow, "budget": executor.ledger.snapshot(),
                "stage_status": dict(executor.stage_status)})
    started = time.monotonic()
    deadline = started + float(budget["wall_seconds"])
    reserve_seconds = min(float(budget["wall_seconds"]) * 0.3,
                          len(task["layers"]) * config["evaluator"]["call_timeout_seconds"] + 3)

    def checkpoint():
        summary["wall_seconds"] = round(time.monotonic() - started, 3)
        summary["budget_ledger"] = executor.ledger.snapshot()
        summary["architecture_calls"] = summary["budget_ledger"]["spent"]
        summary["workflow_state"] = state_builder.build(
            workflow, executor.stage_status, executor.search_records, executor.ledger,
            deadline - time.monotonic())
        write_json(directory / "workflow_spec.json", workflow)
        write_json(directory / "workflow_state.json", summary["workflow_state"])
        write_json(directory / "summary.json", summary)
        append_json(directory / "events.jsonl", {"type": "state_snapshot", "at": now(),
                    "state": summary["workflow_state"]})

    def record_executor_event(event):
        append_json(directory / "events.jsonl", event)
        checkpoint()

    executor.on_event = record_executor_event

    checkpoint()
    try:
        search_stages = workflow["stages"][:-1]
        stop_search = False
        for declared_stage in search_stages:
            stage_id = declared_stage["stage_id"]
            search_limit = declared_stage["budget"]["candidate_evaluations"]
            if stop_search:
                executor.skip_stage(stage_id)
                continue
            while executor.ledger.spent[stage_id] + executor.ledger.reserved[stage_id] < search_limit:
                remaining = deadline - time.monotonic() - reserve_seconds
                if remaining <= 0:
                    summary["stop_reason"] = "search wall budget exhausted; preserve verification time"
                    stop_search = True
                    break
                history = summary["evaluations"]
                fixed = declared_stage["optimizer"]["selection"] == "fixed"
                if fixed:
                    fallback_action = {"optimizer": declared_stage["optimizer"]["selected_id"],
                                       **declared_stage["optimizer"]["parameters"],
                                       "reason": "execute declared fixed workflow stage", "controller": "workflow"}
                else:
                    fallback_action = choose_action("adaptive" if mode in {"adaptive", "llm"} else mode,
                                                   history, config, remaining)
                action = fallback_action
                if selector:
                    action = {**action, "controller": "rule"}
                if selector and len(history) >= 2:
                    try:
                        suggestion = selector.decide(task, space.to_spec(), experiment, history, retrieved, remaining,
                                                     maximum - 1 - summary["architecture_calls"], seed)
                        action = {**fallback_action, **suggestion,
                                  "optimizer": suggestion["optimizer"], "controller": "deepseek",
                                  "fallback_available": True}
                    except RuntimeError as exc:
                        action = {**fallback_action, "controller": "rule_fallback",
                                  "llm_error": str(exc), "fallback_available": True}
                if not history and retrieved:
                    candidate = tuple(retrieved[0]["candidate"])
                    proposal = {"method": "retrieved_prior", "source_entry": retrieved[0]["id"]}
                    action.update(optimizer="retrieved_prior", reason="检索最近的可行架构经验；在当前负载重新评估")
                else:
                    candidate, proposal = proposer.ask(action["optimizer"], history, action.get("mutation_rate", 0.4),
                                                       action.get("acquisition_beta", 1.5))
                if candidate is None:
                    summary["stop_reason"] = "design space exhausted"
                    stop_search = True
                    break
                selected_parameters = {key: action[key] for key in ("mutation_rate", "acquisition_beta") if key in action}
                decision_id = f"decision-{len(summary['decisions']) + 1}"
                current_search = next(s for s in workflow["stages"] if s["stage_id"] == stage_id)["optimizer"]
                if (not fixed and action["optimizer"] != "retrieved_prior" and
                        (current_search.get("selected_id") != action["optimizer"] or
                        current_search.get("parameters", {}) != selected_parameters)):
                    workflow, revision = revise_workflow(
                        workflow, experiment, stage_id, optimizer_id=action["optimizer"],
                        parameters=selected_parameters, stage_status=executor.stage_status[stage_id],
                        decision_event_id=decision_id)
                    revision.update(reason=action["reason"], evidence=copy.deepcopy(summary["workflow_state"]),
                                    controller=action.get("controller", mode), policy_version="legacy-selector.v1")
                    executor.workflow = workflow
                    summary["workflow_spec"] = workflow
                    summary["workflow_revisions"].append(revision)
                    write_json(directory / "workflow_revisions" / f'{workflow["workflow_revision"]:04d}.json', workflow)
                    append_json(directory / "events.jsonl", revision)
                    checkpoint()
                action.update(candidate=list(candidate), proposal=proposal, at=now(), index=len(history), stage_id=stage_id)
                action["decision_event_id"] = decision_id
                action["workflow_revision"] = workflow["workflow_revision"]
                summary["decisions"].append(action)
                append_json(directory / "events.jsonl", {"type": "decision", **action})
                checkpoint()
                evaluation_remaining = deadline - time.monotonic() - reserve_seconds
                if evaluation_remaining <= 0:
                    action["execution_status"] = "not_started"
                    append_json(directory / "events.jsonl", {"type": "decision_not_started",
                                "decision_event_id": decision_id, "at": now()})
                    summary["stop_reason"] = "decision consumed remaining search wall budget"
                    stop_search = True
                    break
                row = executor.evaluate(task, stage_id, evaluator, candidate,
                                        directory / f"eval_{len(history):03d}", evaluation_remaining, run_id)
                row["optimizer"] = action["optimizer"]
                row["index"] = len(history)
                row["stage_id"] = stage_id
                row["workflow_revision"] = workflow["workflow_revision"]
                history.append(row)
                if row["status"] == "completed":
                    if summary["best"] is None or row["metrics"]["edp_uj_cycle"] < summary["best"]["metrics"]["edp_uj_cycle"]:
                        summary["best"] = row
                row["incumbent_edp_uj_cycle"] = summary["best"]["metrics"]["edp_uj_cycle"] if summary["best"] else None
                append_json(directory / "events.jsonl", {"type": "evaluation", **row})
                checkpoint()
                print(f"{run_id} {mode}: {len(history)}/{maximum-1} {action['optimizer']} {list(candidate)} {row['status']}", flush=True)
            else:
                summary["stop_reason"] = "search architecture-call budget exhausted"
            if executor.stage_status[stage_id] == "running":
                executor.complete_stage(stage_id)
            elif executor.stage_status[stage_id] == "pending":
                executor.skip_stage(stage_id)
        best = summary["best"]
        remaining = deadline - time.monotonic()
        if best and remaining > 0:
            checkpoint()
            verification = executor.evaluate(task, "verify", evaluator, best["candidate"],
                                               directory / "verification", remaining, run_id,
                                               chosen_rows=best["rows"])
            executor.complete_stage("verify")
            score = verification.get("metrics")
            relative_error = (abs(score["edp_uj_cycle"] / best["metrics"]["edp_uj_cycle"] - 1) if score else None)
            summary["verification"] = {"evaluation": verification, "relative_error": relative_error,
                                       "matched": relative_error is not None and relative_error <= 0.001,
                                       "tolerance": 0.001, "kind": "timeloop-model replay of saved mapping"}
            append_json(directory / "events.jsonl", {"type": "verification", **summary["verification"]})
        else:
            executor.skip_stage("verify")
        summary["status"] = ("completed_verified" if summary["verification"].get("matched")
                             else "unverified" if best else "no_valid_candidate")
    except KeyboardInterrupt:
        summary.update(status="interrupted", stop_reason="operator interruption")
        executor.terminate("cancelled")
        checkpoint()
        raise
    except Exception as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        executor.terminate("failed")
        checkpoint()
        raise
    finally:
        checkpoint()
    summary["lesson"] = store.remember(summary)
    checkpoint()
    return summary
