"""Fixed logistic regression for semantic zones/C4, with train-only feature ablations."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from equipment_features import ENRICHED_POSITION_FEATURES
from train_position_model import cohort_metrics, evaluate, fit_weighted, model_candidates, round_weights, snapshot_keys_sha256, split_stage_states

ROOT = Path(__file__).resolve().parent
ALGORITHM = "Логистическая регрессия"
METADATA = ["demo_filename", "demo_sha256", "split", "cohort", "round", "tick", "ct_win"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data/position_dataset_70")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    from tactical_features import TACTICAL_FEATURES, ZONE_FEATURES, C4_FEATURES
    stage = args.dataset_dir.resolve()
    data_dir = stage / "tactical"
    out = (args.output_dir or data_dir / "classic").resolve()
    if not out.is_relative_to(data_dir):
        parser.error("Tactical outputs must stay in their separate tactical directory")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "position_model_metrics.json").exists():
        raise ValueError("Completed tactical LR experiment exists; preserve it")
    states_path = data_dir / "position_states.parquet"
    states = pd.read_parquet(states_path)
    train, test, reserved = split_stage_states(states)
    reserved["previously_evaluated_monitoring"] = True
    features = list(TACTICAL_FEATURES)
    old = list(ENRICHED_POSITION_FEATURES)
    ablations = {"equipment_74": old, "zones_only": old + list(ZONE_FEATURES),
                 "c4_only": old + list(C4_FEATURES), "zones_and_c4": features}
    if features != old + list(ZONE_FEATURES) + list(C4_FEATURES) or len(features) != len(set(features)):
        raise ValueError("The tactical feature groups must be disjoint and preserve their canonical order")
    if set(METADATA) & set(features) or not np.isfinite(train[features].to_numpy(dtype=float)).all():
        raise ValueError("Invalid tactical predictors")
    zones_sha = digest(ROOT / "mirage_zones.json")
    manifest = json.loads((data_dir / "feature_manifest.json").read_text(encoding="utf-8"))
    if manifest["zones_sha256"] != zones_sha:
        raise ValueError("Dataset was made with a different semantic-zone geometry")
    algorithm = model_candidates()[ALGORITHM]  # Same imputer/scaler/C=1 as the equipment experiment.
    protocol = {"schema_version": 1, "dataset_sha256": digest(states_path), "feature_set": "tactical",
        "zones_sha256": zones_sha, "feature_manifest_sha256": digest(data_dir / "feature_manifest.json"),
        "features": features, "ablations": ablations, "final_ablation": "zones_and_c4",
        "algorithm": ALGORITHM, "classifier_parameters": algorithm.named_steps["classifier"].get_params(deep=False),
        "preprocessing": "median imputer + StandardScaler, each fitted only on current fit demos",
        "folds": 5, "splitter": "StratifiedGroupKFold(shuffle=True,random_state=42)",
        "training_weights": "equal total weight per round", "threshold": .5,
        "train_demo_sha256": sorted(train.demo_sha256.unique()), "test_demo_sha256": sorted(test.demo_sha256.unique()),
        "reserved_holdout": reserved,
        "evaluation_policy": "All feature ablations use training CV only. Combined final model is fixed in advance. Both 9/5 sets are reused monitoring; five scored only after all tactical families freeze."}
    path = out / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Frozen tactical LR protocol changed")
    write_json(path, protocol)
    started = time.monotonic()
    splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(train[old], train.ct_win, train.demo_filename))
    validation = {}
    for ablation, columns in ablations.items():
        folder = out / "cv" / ablation
        folder.mkdir(parents=True, exist_ok=True)
        oof, folds = np.full(len(train), np.nan), []
        for fold, (fit, val) in enumerate(splits, 1):
            fitting, validating = train.iloc[fit], train.iloc[val]
            fit_names, val_names = set(fitting.demo_filename), set(validating.demo_filename)
            assert fit_names.isdisjoint(val_names)
            estimator = fit_weighted(clone(algorithm), fitting[columns], fitting.ct_win, round_weights(fitting))
            oof[val] = estimator.predict_proba(validating[columns])[:, list(estimator.classes_).index(1)]
            record = {"fold": fold, "train_demos": sorted(fit_names), "validation_demos": sorted(val_names),
                **evaluate(validating.ct_win, oof[val], round_weights(validating))}
            folds.append(record)
            np.savez(folder / f"fold_{fold}_scaler.npz", mean=estimator.named_steps["scaler"].mean_,
                     scale=estimator.named_steps["scaler"].scale_, imputer=estimator.named_steps["imputer"].statistics_)
        if not np.isfinite(oof).all():
            raise ValueError("Incomplete tactical LR out-of-fold predictions")
        validation[ablation] = {"features": columns, **evaluate(train.ct_win, oof, round_weights(train)), "folds": folds}
        saved = train[METADATA].copy()
        saved["row_index"], saved["ct_probability"] = np.arange(len(train)), oof
        saved.to_parquet(folder / "validation_predictions.parquet", index=False)
        if ablation == "zones_and_c4":
            saved.to_parquet(out / "validation_predictions.parquet", index=False)
        write_json(folder / "metrics.json", validation[ablation])
        print(f"Train CV {ablation}: {len(columns)} predictors; round-weighted Brier={validation[ablation]['round_weighted_brier']:.6f}", flush=True)
    write_json(out / "validation_ablations.json", {"final_ablation": "zones_and_c4", "test_used_for_selection": False,
        "partial_feature_sets_tested_on_monitoring": False, "ablations": validation})
    model = fit_weighted(clone(algorithm), train[features], train.ct_win, round_weights(train))
    # Only the predeclared combined model reaches either monitoring set.
    probability = model.predict_proba(test[features])[:, list(model.classes_).index(1)]
    result = {"algorithm": ALGORITHM, **evaluate(test.ct_win, probability, round_weights(test)),
              "selection_metric": "fixed C=1 logistic regression; final combined feature set predeclared",
              "validation_brier": {ALGORITHM: validation["zones_and_c4"]["round_weighted_brier"]},
              "validation": {ALGORITHM: validation["zones_and_c4"]},
              "test_cohorts": cohort_metrics(test, probability), "per_demo": {}}
    for demo, group in test.groupby("demo_filename", sort=True):
        result["per_demo"][demo] = evaluate(group.ct_win, probability[group.index], round_weights(group))
    first = test.sort_values("tick").drop_duplicates(["demo_sha256", "round"])
    result["round_start_accuracy"] = float(np.mean((probability[first.index] >= .5) == first.ct_win.to_numpy()))
    from sklearn.metrics import brier_score_loss
    result["round_start_brier"] = float(brier_score_loss(first.ct_win, probability[first.index]))
    result["phases"] = {label: evaluate(test.loc[mask, "ct_win"], probability[mask], round_weights(test.loc[mask]))
        for label, mask in [("5v5", test.ct_alive.eq(5) & test.t_alive.eq(5)),
                            ("preplant", test.bomb_planted.eq(0)), ("postplant", test.bomb_planted.eq(1))] if mask.any()}
    report = {"schema_version": 1, "feature_set": "tactical", "zones_sha256": zones_sha, "holdout_reused": True,
        "dataset_sha256": protocol["dataset_sha256"], "data_file": states_path.relative_to(ROOT).as_posix(),
        "source_state_dataset_sha256": digest(stage / "equipment/position_states.parquet"),
        "snapshot_keys_sha256": snapshot_keys_sha256(states), "test_snapshot_keys_sha256": snapshot_keys_sha256(test),
        "dataset_demos": int(states.demo_sha256.nunique()), "dataset_states": len(states),
        "train_demos": int(train.demo_sha256.nunique()), "test_demos": int(test.demo_sha256.nunique()),
        "holdout_demos": reserved["demos"], "train_states": len(train), "test_states": len(test), "holdout_states": reserved["states"],
        "train_rounds": len(train[["demo_sha256", "round"]].drop_duplicates()),
        "test_rounds": len(test[["demo_sha256", "round"]].drop_duplicates()), "reserved_holdout": reserved,
        "features": {"С позициями": features}, "models": {"С позициями": result}, "validation_ablations": validation,
        "training": {"folds": 5, "model_count": 21, "elapsed_seconds": time.monotonic() - started,
                     "test_used_for_selection": False, "partial_feature_sets_tested_on_monitoring": False},
        "evaluation": {"selection": "fixed combined model; four ablations evaluated only with train CV",
                       "limitation": "Both 9-demo and 5-demo evaluation sets are reused monitoring, not fresh holdouts"}}
    joblib.dump({"model": model, "features": features, "feature_source": "snapshot", "feature_set": "tactical",
        "zones_sha256": zones_sha, "dataset_sha256": protocol["dataset_sha256"], "data_file": report["data_file"],
        "name": "С позициями", "metrics": {"algorithm": ALGORITHM, "test_accuracy": result["accuracy"], "test_brier": result["brier"],
            "train_matches": report["train_demos"], "test_matches": report["test_demos"]}}, out / "position_model.joblib")
    saved = test[METADATA].copy()
    saved["ct_probability"], saved["variant"], saved["algorithm"] = probability, "С позициями", ALGORITHM
    saved.to_parquet(out / "test_predictions.parquet", index=False)
    write_json(out / "position_model_metrics.json", report)
    print(json.dumps({"algorithm": ALGORITHM, "feature_count": len(features), "accuracy": result["accuracy"],
        "brier": result["brier"], "training": report["training"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
