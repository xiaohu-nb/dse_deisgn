import argparse
import json
import pathlib
import sys

import yaml

from .common import ROOT, write_json
from .controller import run_session
from .evaluators import TimeloopEvaluator
from .memory import ExperienceStore, import_history
from .optimizers import REGISTRY
from .report import render_report
from .space import DesignSpace
from .task import load_task
from .workflow import replay_events


def main():
    parser = argparse.ArgumentParser(description="Explainable RSI DNN hardware DSE pilot")
    parser.add_argument("--config", default=str(ROOT / "configs/demo.yaml"))
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("doctor")
    subs.add_parser("import-history")
    task_parser = subs.add_parser("task")
    task_parser.add_argument("--workload", default="conv_test")
    run = subs.add_parser("run")
    run.add_argument("--workload", default="resnet50")
    run.add_argument("--mode", choices=["adaptive", "llm", "random", "ga", "bo", "rsi-rule", "rsi-fixed", "rsi-llm"], default="adaptive")
    run.add_argument("--seed", type=int)
    run.add_argument("--memory", action="store_true")
    run.add_argument("--max-evals", type=int)
    run.add_argument("--wall-seconds", type=float)
    run.add_argument("--mapping-seed", type=int, help="Native Timeloop random mapper seed (uint32)")
    run.add_argument("--workflow", help="YAML stage template; optionally add --mode rsi-rule for finite actions")
    replay = subs.add_parser("replay", help="Reconstruct workflow state from saved events; does not resume a job")
    replay.add_argument("run_directory")
    report = subs.add_parser("report")
    report.add_argument("--output", default=str(ROOT / "reports/dashboard.html"))
    subs.add_parser("memory")
    args = parser.parse_args()
    if args.command == "replay":
        directory = pathlib.Path(args.run_directory)
        experiment = json.loads((directory / "experiment_spec.json").read_text())
        cfg = json.loads((directory / "config.json").read_text())
        events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines() if line.strip()]
        result = replay_events(events, experiment, cfg["controller"]["batch_size"])
        saved = json.loads((directory / "workflow_state.json").read_text())
        result["matches_saved_state"] = result["workflow_state"] == saved
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["matches_saved_state"] else 2
    config = yaml.safe_load(pathlib.Path(args.config).read_text())
    store = ExperienceStore(ROOT / "data/experience.sqlite")
    if args.command == "import-history":
        print(json.dumps(import_history(store, config["dosa_root"], ROOT / "data/historical"), indent=2))
    elif args.command == "task":
        task = load_task(config["dosa_root"], args.workload)
        path = ROOT / "data/tasks" / f'{task["task_id"]}-{task["fingerprint"][:10]}.json'
        write_json(path, task)
        print(json.dumps(task, ensure_ascii=False, indent=2))
    elif args.command == "doctor":
        space = DesignSpace(config)
        evaluator = TimeloopEvaluator(config)
        import sklearn
        import numpy
        print(json.dumps({"python": sys.version, "feasible_architectures": len(space.candidates),
                          "evaluator_hash": evaluator.protocol_hash, "optimizers": REGISTRY,
                          "environment": {"sklearn": sklearn.__version__, "numpy": numpy.__version__, "pyyaml": yaml.__version__},
                          "protocol": evaluator.protocol}, indent=2))
    elif args.command == "run":
        template = None
        if args.workflow:
            explicit_mode = "--mode" in sys.argv or any(a.startswith("--mode=") for a in sys.argv)
            if args.memory or (explicit_mode and args.mode not in {"rsi-rule", "rsi-fixed", "rsi-llm"}):
                parser.error("--workflow accepts only finite-action RSI modes and cannot combine with --memory")
            template = yaml.safe_load(pathlib.Path(args.workflow).read_text())
            if template is None:
                parser.error("workflow template cannot be empty")
        if args.max_evals is not None:
            config["budget"]["max_architecture_evaluations"] = args.max_evals
        if args.wall_seconds is not None:
            config["budget"]["wall_seconds"] = args.wall_seconds
        if args.mapping_seed is not None:
            if not 0 <= args.mapping_seed <= 0xFFFFFFFF:
                parser.error("--mapping-seed must be in [0, 4294967295]")
            if args.mode not in {"rsi-rule", "rsi-fixed", "rsi-llm"}:
                parser.error("--mapping-seed is currently supported by finite-action RSI modes")
            config["evaluator"]["mapping_seed"] = args.mapping_seed
        evaluator = TimeloopEvaluator(config)
        task = load_task(config["dosa_root"], args.workload)
        write_json(ROOT / "data/tasks" / f'{task["task_id"]}-{task["fingerprint"][:10]}.json', task)
        summary = run_session(config, task, evaluator, store, ROOT / "runs", args.mode,
                              config["seed"] if args.seed is None else args.seed, args.memory,
                              workflow_template=template)
        render_report([summary], pathlib.Path(summary["directory"]) / "report.html", store.all())
        print(json.dumps({"directory": summary["directory"], "status": summary["status"],
                          "calls": summary["architecture_calls"], "seconds": summary["wall_seconds"]}, indent=2))
        return 0 if summary["status"] == "completed_verified" else 2
    elif args.command == "memory":
        print(json.dumps(store.all(), ensure_ascii=False, indent=2))
    elif args.command == "report":
        summaries = [json.loads(p.read_text()) for p in sorted((ROOT / "runs").glob("*/summary.json"))]
        print(render_report(summaries, args.output, store.all()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
