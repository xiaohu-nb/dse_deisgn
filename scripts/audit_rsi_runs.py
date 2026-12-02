"""Read-only trace audit: python -m scripts.audit_rsi_runs runs/<id> [...]."""
import argparse
import json
import pathlib

from rsi_demo.report import render_report
from rsi_demo.workflow import replay_events, validate_workflow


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
    return {"run_id": summary["run_id"], "seed": summary["seed"], "status": summary["status"],
            "seconds": summary["wall_seconds"], "spent": ledger["spent"],
            "mapper_invocations": ledger["mapper_invocations"], "model_invocations": ledger["model_invocations"],
            "actions": [a["action"]["action"] for a in summary["rsi_actions"]],
            "revisions": summary["workflow_spec"]["workflow_revision"], "state_replay_matched": True}, summary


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
