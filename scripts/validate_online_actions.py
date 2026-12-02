"""Real Timeloop contract smoke for all six actions; not an algorithm comparison.

python -m scripts.validate_online_actions --seeds 0 1 2
"""
import argparse
import json

import yaml

from rsi_demo.common import ROOT, write_json
from rsi_demo.controller import run_session
from rsi_demo.evaluators import TimeloopEvaluator
from rsi_demo.memory import ExperienceStore
from rsi_demo.report import render_report
from rsi_demo.rsi_controller import make_action
from rsi_demo.task import load_task
from scripts.audit_rsi_runs import audit


class ContractPolicy:
    """Deliberate action schedule triggered by completed observations, not a learned policy."""
    policy_version = "six-actions-integration.v1"
    run_purpose = "executor_contract_validation"

    def decide(self, context, number):
        stage, count = context["stage_id"], context["stage_evaluations"]
        action, payload = "continue", {}
        if stage == "genetic":
            if count == 2:
                action, payload = "modify", {"parameters": {"mutation_rate": 0.25}}
            elif count == 4:
                action, payload = "reinitialize", {"strategy": "global_random", "initial_candidates": 2}
            elif count == 6:
                if "reallocate" in context["allowed_actions"]:
                    action, payload = "reallocate", {"source_stage": "genetic", "target_stage": "bayesian", "amount": 2}
                else:
                    action, payload = "switch", {"target_stage": "bayesian"}
        elif count == 2:
            action = "stop"
        return make_action(context["workflow_spec"], context["workflow_state"], number, action, payload,
                           reason=f"Integration check: {stage} has {count} completed attempts; exercise {action}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--workload", default="resnet50")
    parser.add_argument("--wall-seconds", type=float, default=180)
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "configs/demo.yaml").read_text())
    config["budget"].update(max_architecture_evaluations=14, wall_seconds=args.wall_seconds)
    # Separate labeled validation runs and experience database from research experiments.
    destination = ROOT / "runs/online-action-validation"
    store = ExperienceStore(destination / "validation.sqlite")
    evaluator = TimeloopEvaluator(config)
    task = load_task(config["dosa_root"], args.workload)
    template = {"schema_version": "1.0", "stages": [
        {"stage_id": "genetic", "optimizer": "ga", "parameters": {"mutation_rate": 0.4}, "candidate_evaluations": 10},
        {"stage_id": "bayesian", "optimizer": "bo", "parameters": {"acquisition_beta": 1.5}, "candidate_evaluations": 3}]}
    results = []
    for seed in args.seeds:
        summary = run_session(config, task, evaluator, store, destination, mode="rsi-rule", seed=seed,
                              workflow_template=template, rsi_policy=ContractPolicy())
        result, _ = audit(summary["directory"])
        expected = {"continue", "modify", "reinitialize", "reallocate", "switch", "stop"}
        if set(result["actions"]) != expected or summary["status"] != "completed_verified":
            raise RuntimeError("incomplete action smoke; inspect saved evidence")
        if (summary["budget_ledger"]["stage_limits"] != {"genetic": 8, "bayesian": 5, "verify": 1} or
            summary["budget_ledger"]["stage_spent"] != {"genetic": 6, "bayesian": 2, "verify": 1}):
            raise RuntimeError("action smoke budget mismatch")
        result["directory"] = summary["directory"]
        result["run_purpose"] = ContractPolicy.run_purpose
        results.append(result)
        write_json(destination / "latest_validation.json", {"purpose": ContractPolicy.run_purpose, "results": results})
        render_report([summary], destination / summary["run_id"] / "report.html")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
