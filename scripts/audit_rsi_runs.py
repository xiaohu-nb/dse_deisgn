"""Read-only trace audit: python -m scripts.audit_rsi_runs runs/<id> [...]."""
import argparse
import json
import pathlib

from rsi_demo.report import render_report
from rsi_demo.workflow import replay_events, validate_workflow


def audit_online_actions(summary, events):
    """Check the declared six-action integration schedule against actual evaluated records."""
    actions = summary["rsi_actions"]
    if {a["action"]["action"] for a in actions} != {"continue", "modify", "reinitialize", "reallocate", "switch", "stop"}:
        raise ValueError("online integration trace is missing an action")
    budget = summary["budget_ledger"]
    if (budget["stage_limits"] != {"genetic": 8, "bayesian": 5, "verify": 1} or
        budget["stage_spent"] != {"genetic": 6, "bayesian": 2, "verify": 1} or
        summary["workflow_state"]["stage_status"] != {"genetic": "stopped", "bayesian": "stopped", "verify": "completed"} or
        summary["workflow_spec"]["workflow_revision"] != 5):
        raise ValueError("online integration stage transitions/budgets mismatch")
    rows = summary["evaluations"]
    if [r["optimizer_epoch"] for r in rows] != [0, 0, 0, 0, 1, 1, 0, 0]:
        raise ValueError("restart epoch did not reach the evaluated candidates")
    if any(summary["decisions"][i]["proposal"].get("strategy") != "global_random" for i in (4, 5)):
        raise ValueError("initialization proposals were not executed")
    if not summary["verification"].get("matched"):
        raise ValueError("incumbent verification did not match")
    for index, event in enumerate(events):
        if event["type"] == "state_snapshot":
            replay = replay_events(events[:index+1], summary["experiment_spec"], summary["config"]["controller"]["batch_size"])
            if replay["workflow_state"] != event["state"]:
                raise ValueError("intermediate state replay mismatch")


def audit(directory):
    directory = pathlib.Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines() if line.strip()]
    experiment = summary["experiment_spec"]
    for snapshot in sorted((directory / "workflow_revisions").glob("*.json")):
        validate_workflow(json.loads(snapshot.read_text()), experiment)
    replayed = replay_events(events, experiment, summary["config"]["controller"]["batch_size"])
    if replayed["workflow_state"] != summary["workflow_state"]:
        raise ValueError(f"state replay mismatch: {directory}")
    records = summary["evaluations"] + ([summary["verification"]["evaluation"]]
                                        if summary["verification"].get("evaluation") else [])
    ledger = summary["budget_ledger"]
    if ledger["spent"] != len(records) or ledger["active_calls"] or ledger["reserved"] or ledger["unknown_tool_cost_calls"]:
        raise ValueError(f"run has incomplete calls/cost accounting: {directory}")
    for cost, counter in (("mapper_calls", "mapper_invocations"), ("model_calls", "model_invocations")):
        if sum(r["cost"][cost] for r in records) != ledger[counter]:
            raise ValueError(f"native cost mismatch: {directory}")
    contract_run = summary.get("run_purpose") == "executor_contract_validation"
    if contract_run:
        audit_online_actions(summary, events)
    return {"run_id": summary["run_id"], "seed": summary["seed"], "status": summary["status"],
            "seconds": summary["wall_seconds"], "spent": ledger["spent"],
            "mapper_invocations": ledger["mapper_invocations"], "model_invocations": ledger["model_invocations"],
            "actions": [a["action"]["action"] for a in summary["rsi_actions"]],
            "revisions": summary["workflow_spec"]["workflow_revision"], "state_replay_matched": True,
            "stage_limits": ledger["stage_limits"], "stage_spent": ledger["stage_spent"],
            "all_action_effects_checked": contract_run}, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+")
    parser.add_argument("--refresh-report", action="store_true", help="Rewrite only each run's HTML report")
    args = parser.parse_args()
    results = []
    for directory in args.directories:
        result, summary = audit(directory)
        if args.refresh_report:
            render_report([summary], pathlib.Path(directory) / "report.html")
        results.append(result)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
