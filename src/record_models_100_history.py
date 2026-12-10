"""Append the verified 100-demo experiment; preserve every prior history row."""

import hashlib
import json
from pathlib import Path

from models_100_replay import load_registry100
from record_experiment_history import plot_history, run_identity
from project_paths import ROOT, project_file


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def append_history(root=ROOT):
    root = Path(root).resolve()
    registry = load_registry100(root)  # Refuse partial or unverified releases.
    folder = root / "data/position_dataset_100/models"
    protocol_path = folder / "protocol.json"
    freeze = json.loads((folder / "freeze.json").read_text(encoding="utf-8"))
    if freeze["artifacts"].get(protocol_path.relative_to(root).as_posix()) != sha(protocol_path):
        raise ValueError("Frozen training protocol changed")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    comparison = registry["_release"]["comparison"]
    history_path = project_file(root, "experiment_history.json")
    before = history_path.read_bytes()
    history = json.loads(before)
    original = protocol["history_runs_before"]
    if history["runs"][:len(original)] != original:
        raise ValueError("Previously recorded results changed")
    if any(row["id"] != run_identity(row) for row in history["runs"]):
        raise ValueError("History contains a changed result")
    archive = root / "data/history/before_position_100"
    archive.mkdir(parents=True, exist_ok=True)
    archive_history = archive / "experiment_history.json"
    if not archive_history.exists():
        if history["runs"] != original:
            raise ValueError("Cannot create original history archive after appending")
        archive_history.write_bytes(before)
        graph = project_file(root, "experiment_history.png")
        if graph.exists():
            (archive / graph.name).write_bytes(graph.read_bytes())
    if json.loads(archive_history.read_bytes())["runs"] != original:
        raise ValueError("The pre-100 history archive differs")
    source = folder / "comparison.json"
    counts = comparison["counts"]
    algorithms = {"lr": "LogisticRegression", "hgb": "HistGradientBoostingClassifier", "mlp": "MLP"}
    for family in ("lr", "hgb", "mlp"):
        key = family + "100"
        metrics = comparison["cohorts"]["control9"][key]
        row = {
            "label": registry['models'][key]['label'],
            "dataset_demos": 100, "train_demos": 76, "test_demos": 9,
            "train_states": counts["train"]["states"], "test_states": counts["control9"]["states"],
            "algorithm": algorithms[family], "accuracy": metrics["accuracy"], "brier": metrics["brier"],
            "accuracy_digits": 2, "brier_digits": 4,
            "source_file": source.relative_to(root).as_posix(), "source_commit": None,
            "source_sha256": sha(source),
            "dataset_sha256": sha(root / "data/position_dataset_100/tactical/position_states.parquet"),
            "feature_set": "tactical", "features": 136, "test_cohort": "control9",
            "holdout_demos": 5, "holdout_reused": True,
            "fresh_holdout_demos": 10, "fresh_holdout_used_for_selection": False,
            "fresh_metrics": comparison["cohorts"]["fresh10"][key],
            "reused5_metrics": comparison["cohorts"]["control5"][key],
            "validation": comparison["oof100"][family],
            "parameters_transferred_from_70": True, "new_tuning": False,
            "comparison_note": "History axis uses old control9, as prior70 runs did. Paired70/100 on the same fresh10 is stored separately in comparison.json. OOF populations differ.",
        }
        row["id"] = run_identity(row)
        existing = [old for old in history["runs"] if old["id"] == row["id"]]
        if existing and existing[0] != row:
            raise ValueError("Existing 100-demo history result differs")
        if not existing:
            history["runs"].append(row)
    encoded = json.dumps(history, ensure_ascii=False, indent=2).encode("utf-8")
    temporary = history_path.with_suffix(".json.pending")
    temporary.write_bytes(encoded)
    temporary.replace(history_path)
    if root == ROOT:
        plot_history(history)
    return {"historical_runs": len(history["runs"]), "preserved_runs": len(original),
            "history_sha256": sha(history_path), "baseline_archive_sha256": sha(archive_history)}


if __name__ == "__main__":
    print(json.dumps(append_history(), ensure_ascii=False))
