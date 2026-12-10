r"""Frozen LR calibration experiment, with nested demo splits and preserved models.

Run once: .venv\Scripts\python.exe calibrate_probabilities.py
Fresh cohort later: add --evaluate-new path/to/new_tactical_states.parquet
                     --output-dir data/position_dataset_100/fresh_calibration_check
No existing completed output is overwritten.
"""

import argparse
from dataclasses import asdict
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from probability_calibration import (SigmoidMapper, CalibratedProbabilityModel,
                                    calibration_bins, calibration_selected)
from tune_tactical_lr import make_model
from tuning_common import (ROOT, METADATA, digest, read_json, write_json, load_context,
                           evaluate, round_weights, prediction_rows)

OUT = ROOT / "data/position_dataset_70/calibration"
OLD = ROOT / "data/position_dataset_70/tactical/tuning/classic"


def score(frame, probability):
    result = evaluate(frame.ct_win, probability, round_weights(frame))
    result["calibration_bins"] = calibration_bins(frame.ct_win, probability)
    result["demos"] = int(frame.demo_sha256.nunique())
    result["rounds"] = int(frame[["demo_sha256", "round"]].drop_duplicates().shape[0])
    return result


def save_prediction_pair(folder, name, frame, raw, calibrated, row_indices=None):
    saved = prediction_rows(frame, raw, row_indices).rename(columns={"ct_probability": "raw_probability"})
    saved["calibrated_probability"] = calibrated
    saved.to_parquet(folder / name, index=False)


def assert_preserved(preservation):
    for name, expected in preservation.items():
        if digest(ROOT / name) != expected:
            raise ValueError("Old artifact changed: " + name)


def freeze_plan(context):
    selection = read_json(OLD / "selection.json")
    release = read_json(ROOT / "defense_release.json")
    preservation = {path: digest(ROOT / path) for model in release["models"].values() for path in model["artifacts"]}
    paths = [context.states_path, context.plan_path, context.manifest_path, context.zones_path,
             OLD / "selection.json", OLD / "validation_predictions.parquet", OLD / "test_predictions.parquet",
             OLD / "reused5_predictions.parquet", ROOT / "probability_calibration.py", ROOT / "calibrate_probabilities.py"]
    preservation.update({path.relative_to(ROOT).as_posix(): digest(path) for path in paths})
    folds = []
    for number, (fit, val) in enumerate(context.splits(), 1):
        old = pd.read_parquet(OLD / "candidates" / selection["selected_candidate"] / f"fold_{number}/validation_predictions.parquet")
        if old.row_index.tolist() != val.tolist():
            raise ValueError("Outer split differs from the historical LR split")
        fitting = context.train.iloc[fit]
        inner = []
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=8400 + number)
        for part, (inner_fit, inner_val) in enumerate(splitter.split(fitting[context.features], fitting.ct_win, fitting.demo_filename), 1):
            inner.append({"fold": part, "fit_row_indices": fit[inner_fit].tolist(), "validation_row_indices": fit[inner_val].tolist(),
                          "fit_demos": sorted(fitting.iloc[inner_fit].demo_filename.unique()),
                          "validation_demos": sorted(fitting.iloc[inner_val].demo_filename.unique())})
        folds.append({"fold": number, "fit_row_indices": fit.tolist(), "validation_row_indices": val.tolist(),
                      "fit_demos": sorted(context.train.iloc[fit].demo_filename.unique()),
                      "validation_demos": sorted(context.train.iloc[val].demo_filename.unique()), "inner": inner})
    plan = {"schema_version": 1, "experiment": "lr_probability_calibration_70", "features": context.features,
            "selected_base_parameters": selection["selected_parameters"], "counts": context.counts, "folds": folds,
            "method": "p_cal = sigmoid(a * logit(clip(p,1e-8,1-1e-8)) + b), a>=0; weighted log loss + 1e-6*a^2",
            "calibration_weights": "mean-one inverse states per round within calibration fit",
            "final": "unchanged full56 LR + mapper fitted only on existing56 training OOF probabilities",
            "selection": {"primary": "pooled nested OOF Brier reduction >=0.0005",
                          "guardrails": ["round-weighted Brier no worse within1e-6", "logloss no worse within1e-6",
                                         "accuracy reduction <=0.005", "Brier improved in at least3 of5 outer folds"]},
            "new_fits": {"inner_lr": 25, "outer_lr": 5, "final_base_lr": 0, "sigmoid": 6},
            "monitoring_used_for_selection": False, "history_runs_before": len(read_json(ROOT / "experiment_history.json")["runs"]),
            "limitations": ["LR parameters were previously selected using the same outer OOF; nested calibration isolates mapper fitting, not historical hyperparameter selection.",
                            "Controls9/5 were repeatedly viewed previously; neither is a fresh independent test.",
                            "Calibration seeks better probabilities; no accuracy target or guaranteed improvement.",
                            "States within a round/match are dependent; bin counts are not independent trials."],
            "preserved_sources": preservation}
    if OUT.exists() and any(OUT.iterdir()):
        raise ValueError("Calibration output already exists; preserve it and use a new experiment directory")
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "plan.json", plan)
    return plan


def run_experiment():
    context = load_context()
    plan = freeze_plan(context)
    train, features = context.train, context.features
    parameters = {"id": "frozen_lr", **plan["selected_base_parameters"]}
    oof_raw = np.full(len(train), np.nan)
    oof_calibrated = np.full(len(train), np.nan)
    records = []
    start = time.monotonic()
    for fold in plan["folds"]:
        number = fold["fold"]
        folder = OUT / f"fold_{number}"
        folder.mkdir()
        fit, val = np.array(fold["fit_row_indices"]), np.array(fold["validation_row_indices"])
        inner_oof = np.full(len(train), np.nan)
        for inner in fold["inner"]:
            fitting, validating = train.iloc[inner["fit_row_indices"]], train.iloc[inner["validation_row_indices"]]
            model = make_model(parameters)
            model.fit(fitting[features], fitting.ct_win, classifier__sample_weight=round_weights(fitting))
            inner_oof[inner["validation_row_indices"]] = model.predict_proba(validating[features])[:, list(model.classes_).index(1)]
            joblib.dump(model, folder / f"inner_{inner['fold']}.joblib", compress=3)
        if not np.isfinite(inner_oof[fit]).all() or np.isfinite(inner_oof[val]).any():
            raise ValueError("Inner OOF coverage/leakage failure")
        mapper = SigmoidMapper.fit(inner_oof[fit], train.iloc[fit].ct_win, round_weights(train.iloc[fit]))
        prediction_rows(train.iloc[fit], inner_oof[fit], fit).to_parquet(folder / "calibration_fit_scores.parquet", index=False)
        raw_model = make_model(parameters)
        raw_model.fit(train.iloc[fit][features], train.iloc[fit].ct_win,
                      classifier__sample_weight=round_weights(train.iloc[fit]))
        raw = raw_model.predict_proba(train.iloc[val][features])[:, list(raw_model.classes_).index(1)]
        old = pd.read_parquet(OLD / "candidates" / read_json(OLD / "selection.json")["selected_candidate"] / f"fold_{number}/validation_predictions.parquet")
        np.testing.assert_allclose(raw, old.ct_probability, rtol=0, atol=1e-8)
        calibrated = mapper.transform(raw)
        oof_raw[val], oof_calibrated[val] = raw, calibrated
        joblib.dump(raw_model, folder / "base_model.joblib", compress=3)
        write_json(folder / "mapper.json", asdict(mapper))
        save_prediction_pair(folder, "validation_predictions.parquet", train.iloc[val], raw, calibrated, val)
        record = {"fold": number, "baseline": score(train.iloc[val], raw), "calibrated": score(train.iloc[val], calibrated),
                  "mapper": asdict(mapper), "fit_demos": fold["fit_demos"], "validation_demos": fold["validation_demos"]}
        write_json(folder / "metrics.json", record)
        records.append(record)
        print(f"Fold {number}: Brier {record['baseline']['brier']:.6f} -> {record['calibrated']['brier']:.6f}", flush=True)
    if not np.isfinite(oof_calibrated).all():
        raise ValueError("Outer OOF coverage failure")
    baseline, candidate = score(train, oof_raw), score(train, oof_calibrated)
    selected, checks = calibration_selected(baseline, candidate, records)
    # Decision is frozen before any new prediction on monitoring data.
    decision = {"selected_for_use": selected, "checks": checks, "basis": "nested training OOF only",
                "baseline": baseline, "calibrated": candidate, "folds": records}
    write_json(OUT / "selection.json", decision)
    save_prediction_pair(OUT, "validation_predictions.parquet", train, oof_raw, oof_calibrated)
    mapper = SigmoidMapper.fit(oof_raw, train.ct_win, round_weights(train))
    original = joblib.load(OLD / "position_model.joblib")
    calibrated_model = CalibratedProbabilityModel(original["model"], mapper, features)
    bundle = {**original, "model": calibrated_model, "experiment": "lr_probability_calibration_70",
              "selected_for_use": selected, "base_model_sha256": digest(OLD / "position_model.joblib"),
              "calibration": asdict(mapper)}
    joblib.dump(bundle, OUT / "position_model.joblib", compress=3)
    write_json(OUT / "mapper.json", asdict(mapper))
    write_json(OUT / "feature_schema.json", {"features": features, "feature_set": "tactical", "count": len(features)})
    all_states = pd.read_parquet(context.states_path)
    comparison = {"schema_version": 1, "algorithm": "LR + sigmoid calibration", "selected_for_use": selected,
                  "selection": checks, "oof": {"baseline": baseline, "calibrated": candidate},
                  "folds": records, "limitations": plan["limitations"], "final_mapper": asdict(mapper)}
    for split, key, old_name in [("test", "control9", "test_predictions.parquet"), ("holdout", "control5", "reused5_predictions.parquet")]:
        frame = all_states[all_states.split.eq(split)].copy().reset_index(drop=True)
        old_predictions = pd.read_parquet(OLD / old_name)
        pd.testing.assert_frame_equal(frame[METADATA], old_predictions[METADATA], check_exact=True)
        raw = original["model"].predict_proba(frame[features])[:, list(original["model"].classes_).index(1)]
        np.testing.assert_allclose(raw, old_predictions.ct_probability, rtol=0, atol=1e-12)
        calibrated = calibrated_model.predict_proba(frame[features])[:, 1]
        comparison[key] = {"baseline": score(frame, raw), "calibrated": score(frame, calibrated)}
        save_prediction_pair(OUT, old_name, frame, raw, calibrated)
    comparison["elapsed_seconds"] = time.monotonic() - start
    write_json(OUT / "comparison.json", comparison)
    write_json(OUT / "position_model_metrics.json", comparison)
    assert_preserved(plan["preserved_sources"])
    write_json(OUT / "training_complete.json", {"selected_for_use": selected, "old_sources_unchanged": True,
               "source_files_checked": len(plan["preserved_sources"]), "elapsed_seconds": comparison["elapsed_seconds"],
               "fits": plan["new_fits"], "artifacts": {p.relative_to(OUT).as_posix(): digest(p) for p in OUT.rglob("*") if p.is_file()}})
    print({"selected_for_use": selected, "checks": checks, "seconds": comparison["elapsed_seconds"]}, flush=True)


def evaluate_new(states_path, output_dir):
    """One frozen-artifact evaluation on a caller-reserved genuinely new cohort."""
    destination = Path(output_dir).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Fresh evaluation destination is not empty; preserve the previous result")
    states = pd.read_parquet(states_path)
    known = pd.read_parquet(ROOT / "data/position_dataset_70/tactical/position_states.parquet", columns=["demo_sha256", "demo_filename"])
    if set(states.demo_sha256) & set(known.demo_sha256) or set(states.demo_filename) & set(known.demo_filename):
        raise ValueError("Fresh evaluation contains a previously used demo")
    if states.duplicated(["demo_sha256", "tick"]).any():
        raise ValueError("Duplicate fresh states")
    bundle = joblib.load(OUT / "position_model.joblib")
    model = bundle["model"]
    raw = model.base_model.predict_proba(states[model.features])[:, list(model.base_model.classes_).index(1)]
    calibrated = model.predict_proba(states[model.features])[:, 1]
    destination.mkdir(parents=True, exist_ok=True)
    save_prediction_pair(destination, "predictions.parquet", states, raw, calibrated)
    write_json(destination / "comparison.json", {"baseline": score(states, raw), "calibrated": score(states, calibrated),
               "training_performed": False, "model_sha256": digest(OUT / "position_model.joblib"),
               "states_sha256": digest(states_path), "selection_sha256": digest(OUT / "selection.json"),
               "disjoint_from_all_prior70_demos": True,
               "note": "Caller must reserve this cohort before viewing outcomes. This command does not select a model or refit calibration."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-new", type=Path)
    parser.add_argument("--output-dir", type=Path)
    arguments = parser.parse_args()
    with threadpool_limits(limits=4):
        if arguments.evaluate_new:
            if arguments.output_dir is None:
                parser.error("--evaluate-new requires a separate --output-dir")
            evaluate_new(arguments.evaluate_new, arguments.output_dir)
        else:
            run_experiment()
