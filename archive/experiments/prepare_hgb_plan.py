"""Freeze the bounded HGB grid and preserve all earlier tracked artifacts."""

import itertools
import json
import shutil
import subprocess
from pathlib import Path

from tuning_common import ROOT, digest, load_context, read_json, write_json

PLAN = ROOT / "hgb_plan.json"
OUT = ROOT / "data/position_dataset_70/tactical/hgb"
ARCHIVE = ROOT / "data/history/before_hgb"


def main():
    context = load_context()
    if PLAN.exists():
        existing = read_json(PLAN)
        if existing["source_tuning_plan_sha256"] != context.plan_sha256:
            raise ValueError("Existing HGB plan belongs to different source data")
        print("Frozen HGB plan already exists; preserving it", digest(PLAN), flush=True)
        return
    history = read_json(ROOT / "experiment_history.json")
    if len(history["runs"]) != 16:
        raise ValueError("Archive the existing sixteen runs before starting HGB")
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for name in ["experiment_history.json", "experiment_history.png"]:
        source, target = ROOT / name, ARCHIVE / name
        if target.exists() and digest(target) != digest(source):
            raise ValueError("The immutable pre-HGB history archive already differs")
        if not target.exists():
            shutil.copy2(source, target)
    OUT.mkdir(parents=True, exist_ok=True)
    # Data/results are immutable; implementation/UI/docs can change for this new task.
    extensions = {".json", ".png", ".joblib", ".keras", ".npz", ".parquet", ".csv", ".xlsx", ".pkl"}
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8").split("\0")
    preserved = {}
    for relative in tracked:
        if not relative or relative in {"experiment_history.json", "experiment_history.png", "hgb_plan.json"}:
            continue
        path = ROOT / relative
        if path.suffix.lower() not in extensions or path.is_relative_to(OUT):
            continue
        if not path.is_file():
            raise ValueError(f"Tracked prior artifact is missing: {relative}")
        preserved[relative] = digest(path)
    for name in ["experiment_history.json", "experiment_history.png"]:
        path = ARCHIVE / name
        preserved[path.relative_to(ROOT).as_posix()] = digest(path)
    write_json(OUT / "baseline_preservation.json", preserved)
    candidates = []
    for lr, leaves, l2 in itertools.product([.05, .1], [7, 15, 31], [0., 1., 10.]):
        candidates.append({"id": f"hgb_lr_{str(lr).replace('.', '_')}_leaf_{leaves}_l2_{int(l2)}",
            "learning_rate": lr, "max_leaf_nodes": leaves, "l2_regularization": l2,
            "max_iter": 200, "min_samples_leaf": 40, "early_stopping": False,
            "max_bins": 255, "random_state": 42})
    plan = {"schema_version": 1, "experiment": "hgb", "feature_set": "tactical",
        "source_tuning_plan_sha256": context.plan_sha256, "dataset": context.plan["dataset"],
        "features": context.features, "output_dir": OUT.relative_to(ROOT).as_posix(), "candidates": candidates,
        "evaluation": {"primary": "pooled OOF unweighted accuracy", "threshold": .5,
            "secondary": "round_weighted_brier", "accuracy_tolerance": 1e-12, "tertiary": "candidate plan order",
            "folds": 5, "splitter": "StratifiedGroupKFold(shuffle=True,random_state=42)",
            "monitoring_used_for_selection": False, "both_monitoring_sets_reused": True},
        "training": {"weights": "mean-one inverse snapshots per round inside each fit partition",
            "scaler": False, "imputer": False, "binner": "native HGB, fitted only on training-fold predictors",
            "threads": 4, "early_stopping": False},
        "budget": {"candidates": 18, "cv_fits": 90, "final_fits": 1},
        "preservation": {"file": (OUT / "baseline_preservation.json").relative_to(ROOT).as_posix(),
            "artifacts": len(preserved), "archive": ARCHIVE.relative_to(ROOT).as_posix(), "prior_history_runs": 16,
            "policy": "all tracked prior data/model/result artifacts, except mutable current history JSON/PNG; old history archived"},
        "note": "Exploratory comparison on already viewed 9/5 monitoring sets. All candidate/final selection is train-only; no fresh holdout claim."}
    write_json(PLAN, plan)
    print(json.dumps({"plan_sha256": digest(PLAN), "configs": len(candidates), "old_artifacts_preserved": len(preserved),
        "cv_fits": 90, "history_runs_archived": 16}, indent=2), flush=True)


if __name__ == "__main__":
    main()
