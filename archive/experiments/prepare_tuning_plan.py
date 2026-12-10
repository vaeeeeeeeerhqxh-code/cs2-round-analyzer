"""Freeze a bounded training-only hyperparameter search and preserve prior results."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/position_dataset_70/tactical/tuning"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    files = {"states": "data/position_dataset_70/tactical/position_states.parquet",
             "events": "data/position_dataset_70/events/events.parquet",
             "feature_manifest": "data/position_dataset_70/tactical/feature_manifest.json",
             "zones_file": "mirage_zones.json"}
    dataset = {**files, "states_sha256": digest(ROOT / files["states"]),
               "events_sha256": digest(ROOT / files["events"]),
               "feature_manifest_sha256": digest(ROOT / files["feature_manifest"]),
               "zones_sha256": digest(ROOT / files["zones_file"]), "features": 136,
               "train_demos": 56, "train_states": 22808, "monitoring9_demos": 9,
               "monitoring9_states": 3948, "reused5_demos": 5, "reused5_states": 2334}
    lr = [{"id": f"lr_c_{str(c).replace('.', '_')}_{'balanced' if weight else 'none'}", "C": c,
           "class_weight": weight, "solver": "lbfgs", "max_iter": 2000}
          for weight in [None, "balanced"] for c in [.001, .01, .1, 1., 10., 100.]]
    gru = [{"id": "gru_baseline32", "units": 32, "learning_rate": .001, "dropout": .1, "l2": 0.},
           {"id": "gru_small16_regularized", "units": 16, "learning_rate": .0005, "dropout": .3, "l2": .0001},
           {"id": "gru_wide64_regularized", "units": 64, "learning_rate": .0005, "dropout": .2, "l2": .0001}]
    mlp = [{"id": f"mlp_{'_'.join(map(str, widths))}_{profile}", "widths": widths,
            "learning_rate": lr, "dropout": drop, "l2": l2}
           for profile, lr, drop, l2 in [("standard", .001, .1, .0001), ("regularized", .0005, .3, .001)]
           for widths in [[32], [64, 32], [128, 64]]]
    plan = {"schema_version": 1, "dataset": dataset, "output_dir": OUT.relative_to(ROOT).as_posix(),
            "evaluation": {"primary": "accuracy", "secondary": "round_weighted_brier", "threshold": .5,
                           "folds": 5, "seed": 42, "splitter": "StratifiedGroupKFold(shuffle=True,random_state=42)",
                           "aggregation": "pooled out-of-fold predictions over all 22808 training anchors",
                           "selection": "maximum pooled unweighted accuracy at threshold0.5; ties within1e-12 use lower round-weighted Brier, then candidate plan order",
                           "accuracy_tolerance": 1e-12, "monitoring_used_for_selection": False,
                           "both_monitoring_sets_previously_viewed": True,
                           "inference_policy": "No prediction on either monitoring set until final selected artifacts for all three families exist and their choices are frozen"},
            "training": {"weights": "mean-one inverse snapshots-per-round inside each fit partition",
                         "preprocessing": "fit imputer/scaler/event vocabulary only on each training fold",
                         "fold_seed": "42 + fold_number", "final_seed": 42,
                         "early_stopping": "lexicographic validation accuracy then round-weighted Brier; no monitoring access",
                         "accuracy_tolerance": 1e-12, "brier_tie_min_delta": 1e-6,
                         "event_gru": {"max_epochs": 20, "patience": 4, "batch_size": 128,
                                       "max_events": 256, "event_projection": 32, "state_dense": 32, "decision_dense": 32,
                                       "l2_policy": "event_projection/position_state/decision Dense kernels and GRU input kernel; excludes recurrent kernel,bias,embeddings,output",
                                       "dropout_policy": "memory and decision dropout; recurrent_dropout0",
                                       "augmentation": "within-side round-consistent slot permutations"},
                         "mlp": {"max_epochs": 35, "patience": 5, "batch_size": 128,
                                 "dropout_policy": "one dropout after first hidden Dense", "l2_policy": "hidden Dense kernels"},
                         "final_epochs": "integer median of selected candidate's five best fold epochs, at least one"},
            "families": {"classic": {"candidates": lr}, "event_gru": {"candidates": gru}, "mlp": {"candidates": mlp}},
            "budget": {"classic_candidates": 12, "gru_candidates": 3, "mlp_candidates": 6,
                       "cv_fits": 105, "final_fits": 3},
            "note": "Exploratory tuning aligned with accuracy, unlike previous Brier-based selection. Old9/5 are reused monitoring and cannot establish a new independent performance claim."}
    file = ROOT / "tuning_plan.json"
    if file.exists() and json.loads(file.read_text(encoding="utf-8")) != plan:
        raise ValueError("The preregistered tuning plan differs; do not overwrite a running experiment")
    if not file.exists():
        file.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    archive = ROOT / "data/history/before_tuning"
    archive.mkdir(parents=True, exist_ok=True)
    for name in ["experiment_history.json", "experiment_history.png"]:
        target = archive / name
        if target.exists() and target.read_bytes() != (ROOT / name).read_bytes():
            raise ValueError("Existing history archive differs")
        if not target.exists():
            shutil.copy2(ROOT / name, target)
    tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    paths = [ROOT / p for p in tracked if Path(p).suffix in {".parquet", ".joblib", ".keras", ".npz", ".json", ".csv", ".png"}
             and not p.startswith(".vscode/") and (ROOT / p).is_file() and p not in {"experiment_history.json", "experiment_history.png"}]
    paths.extend([archive / "experiment_history.json", archive / "experiment_history.png"])
    preserved = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot = OUT / "baseline_preservation.json"
    if snapshot.exists() and json.loads(snapshot.read_text(encoding="utf-8")) != preserved:
        raise ValueError("Existing preservation manifest differs")
    if not snapshot.exists():
        snapshot.write_text(json.dumps(preserved, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"plan_sha256": digest(file), "preserved_files": len(preserved), "budget": plan["budget"]}, indent=2))


if __name__ == "__main__":
    main()
