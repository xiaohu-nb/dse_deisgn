"""Provenanced observations; candidate lessons are never silently treated as facts."""
import json
import pathlib
import sqlite3

from .common import now, sha, stable_hash, write_json
from .task import distance, load_task


class ExperienceStore:
    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute("CREATE TABLE IF NOT EXISTS entries (id TEXT PRIMARY KEY, kind TEXT, payload TEXT)")

    def put(self, key, kind, payload):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO entries VALUES (?,?,?)",
                            (key, kind, json.dumps(payload, ensure_ascii=False, allow_nan=False)))

    def all(self):
        return [{"id": k, "kind": kind, **json.loads(p)} for k, kind, p in
                self.db.execute("SELECT id,kind,payload FROM entries ORDER BY id")]

    def retrieve(self, task, protocol_hash, space, limit=3):
        found = []
        for entry in self.all():
            if not entry.get("candidate") or not entry.get("features"):
                continue
            if entry["kind"] == "session" and not entry.get("verified"):
                continue
            if not space.valid(entry["candidate"]):
                continue
            d = distance(task["features"], entry["features"])
            found.append({**entry, "distance": d,
                          "same_evaluator_protocol": entry.get("evaluator_hash") == protocol_hash,
                          "use": "architecture candidate only; re-evaluate on target task"})
        return sorted(found, key=lambda x: (x["distance"], not x["same_evaluator_protocol"], x["id"]))[:limit]

    def remember(self, summary):
        good = [r for r in summary["evaluations"] if r["status"] == "completed"]
        contributions = {}
        incumbent = None
        for row in summary["evaluations"]:
            name = row["optimizer"]
            c = contributions.setdefault(name, {"attempted_calls": 0, "successful_calls": 0,
                                                "failed_calls": 0, "wall_seconds": 0, "incumbent_updates": 0})
            c["attempted_calls"] += 1
            c["wall_seconds"] += row.get("wall_seconds", 0)
            if row["status"] != "completed":
                c["failed_calls"] += 1
                continue
            c["successful_calls"] += 1
            score = row["metrics"]["edp_uj_cycle"]
            if incumbent is None or score < incumbent:
                c["incumbent_updates"] += 1
                incumbent = score
        best = summary.get("best")
        priors = []
        for decision, row in zip(summary["decisions"], summary["evaluations"]):
            if row["optimizer"] == "retrieved_prior":
                score = row["metrics"]["edp_uj_cycle"] if row.get("metrics") else None
                priors.append({"source_entry": decision["proposal"]["source_entry"],
                               "candidate": row["candidate"], "status": row["status"], "target_edp_uj_cycle": score,
                               "best_later_edp_uj_cycle": best["metrics"]["edp_uj_cycle"] if best else None,
                               "outperformed_later_in_this_path": bool(best and score and best["metrics"]["edp_uj_cycle"] < score),
                               "interpretation": "within-path observation, not causal evidence of transfer harm/benefit"})
        payload = {"task": summary["task"]["id"], "features": summary["task"]["features"],
                   "task_fingerprint": summary["task"]["fingerprint"],
                   "evaluator_hash": summary["evaluator_hash"], "budget": summary["config"]["budget"],
                   "candidate": best["candidate"] if best else None,
                   "verified": summary.get("verification", {}).get("matched", False),
                   "mode": summary["mode"], "seed": summary["seed"],
                   "score": best["metrics"]["edp_uj_cycle"] if best else None,
                   "units": "uJ*cycle", "method_observations": contributions,
                   "prior_target_observations": priors,
                   "lesson_status": "candidate_unvalidated", "split": "pilot",
                   "lesson": ("Retrieved prior was outperformed later on this task; retain global exploration and validate strength in matched trials."
                              if any(p["outperformed_later_in_this_path"] for p in priors) else
                              "Successful architecture is a candidate prior for nearby tasks; target re-evaluation required."),
                   "limitations": ["Single path; optimizer contributions are not causal comparisons.",
                                   "No held-out generalization or strategy superiority established."],
                   "source": summary["directory"], "created_at": now()}
        if "rsi_actions" in summary:
            payload["strategy_experience"] = {
                "run_purpose": summary.get("run_purpose", "search_experiment"),
                "status": "candidate_unvalidated", "policy": summary["rsi_policy"],
                "workflow_id": summary["workflow_spec"]["workflow_id"],
                "final_revision": summary["workflow_spec"]["workflow_revision"],
                "workflow_fingerprint": summary["workflow_spec"]["fingerprint"],
                "task_fingerprint": summary["task"]["fingerprint"],
                "design_space_fingerprint": summary["design_space_spec"]["fingerprint"],
                "evaluator_protocol_hash": summary["evaluator_hash"],
                "controller_cost": summary["rsi_cost"],
                "actions": summary["rsi_actions"],
                "evidence_events": str(pathlib.Path(summary["directory"])/"events.jsonl"),
                "use": "descriptive evidence only; no automated policy promotion or causal action reward"}
        self.put(summary["run_id"], "session", payload)
        return payload


def import_history(store, dosa_root, destination):
    root = pathlib.Path(dosa_root)
    destination = pathlib.Path(destination)
    sources = ["rsi/priors/resnet50_seed0_optimized_147e8ec.json",
               "rsi/experiments/t1-corrected-resnext50-seeds1-6/analysis.json",
               "rsi/experiments/t2-t3-20261126-074502/progress.json",
               "rsi/experiments/t2-t3-20261126-074502/stopped.json"]
    manifest = []
    for rel in sources:
        path = root / rel
        if not path.is_file():
            manifest.append({"source": str(path), "status": "missing"})
            continue
        payload = json.loads(path.read_text())
        digest = sha(path)
        snapshot = destination / f"{path.stem}-{digest[:10]}.json"
        write_json(snapshot, payload)
        common = {"source": str(path), "source_sha256": digest, "snapshot": str(snapshot),
                  "original": payload, "units": "uJ*cycle", "evaluator_hash": "historical-dosa-unknown-protocol",
                  "lesson_status": "historical_observation", "split": "historical_pilot",
                  "limitations": ["DOSA retries/cost and mapping protocol differ; scores are not comparable to demo scores."]}
        if "hardware_elites" in payload:
            features = load_task(root, payload["source_task"])["features"]
            for i, candidate in enumerate(payload["hardware_elites"]):
                store.put(f"historical-{digest}-{i}", "historical_prior",
                          {**common, "task": payload["source_task"], "features": features, "candidate": candidate})
        else:
            common["incomplete_study"] = "t2-t3" in rel
            store.put(f"historical-{digest}", "historical_study", common)
        manifest.append({"source": str(path), "sha256": digest, "snapshot": str(snapshot), "status": "imported"})
    write_json(destination / "manifest.json", manifest)
    return manifest
