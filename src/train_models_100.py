"""Train the frozen LR/HGB/MLP configurations on76train demos, with no test fitting."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from models_100_common import (ROOT, STAGE, OUT, FAMILIES, LABELS, OLD_DIRS, CALIBRATION_70,
    primary_artifacts, old_primary_artifacts, prepare_policy, prepare_protocol, assert_old_preserved, load_dataset,
    make_splits, metrics, choose_default, schema_and_scaler, cohort_fingerprint)
from probability_calibration import SigmoidMapper, CalibratedProbabilityModel, calibration_selected
from tune_tactical_lr import make_model as make_lr
from tuning_common import digest, read_json, write_json, prediction_rows, round_weights
from project_paths import SRC, project_file, source_file


def freeze_training_plan(protocol, pieces):
    path = OUT / "plan.json"
    train, features = pieces["train"], protocol["features"]
    folds = []
    for number, (fit, val) in enumerate(make_splits(train, features), 1):
        inner = []
        fitting = train.iloc[fit]
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=9400 + number)
        for i, (f, v) in enumerate(splitter.split(fitting[features], fitting.ct_win, fitting.demo_filename), 1):
            inner.append({"fold": i, "fit_indices": fit[f].tolist(), "validation_indices": fit[v].tolist()})
        folds.append({"fold": number, "fit_indices": fit.tolist(), "validation_indices": val.tolist(),
                      "fit_demos": sorted(train.iloc[fit].demo_sha256.unique()),
                      "validation_demos": sorted(train.iloc[val].demo_sha256.unique()), "calibration_inner": inner})
    inputs = [OUT / "protocol.json", STAGE / "tactical/position_states.parquet", STAGE / "tactical/feature_manifest.json",
              STAGE / "tactical/validation.json", STAGE / "data_validation.json", STAGE / "collection_summary.json",
              SRC / "models_100_common.py", SRC / "train_models_100.py", SRC / "probability_calibration.py",
              SRC / "tune_tactical_lr.py", SRC / "tune_tactical_mlp.py", SRC / "state_mlp.py",
              SRC / "tuning_common.py", SRC / "train_position_model.py", SRC / "tactical_features.py",
              SRC / "evaluate_models_100.py", SRC / "verify_models_100.py", SRC / "project_paths.py"]
    plan = {"schema_version": 1, "protocol_sha256": digest(OUT / "protocol.json"), "folds": folds,
            "inputs": {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
            "cohorts": {key: cohort_fingerprint(frame) for key, frame in pieces.items()},
            "final_base_fits": 3, "outer_fits": 15, "inner_calibration_lr_fits": 25,
            "fresh_inference_performed": False}
    if path.exists() and read_json(path) != plan:
        raise ValueError("Immutable training plan changed")
    write_json(path, plan)
    return plan


def assert_plan(plan):
    """Authorize fitting only against the executing code, never its archive."""
    for path, expected in plan["inputs"].items():
        current = source_file(ROOT, path) if path.endswith(".py") else project_file(ROOT, path)
        if digest(current) != expected:
            raise ValueError("Frozen training input changed: " + path)


def get_tf():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.experimental.enable_op_determinism()
    return tf


def train_model(family, fitting, directory, protocol, seed, tf=None):
    """No validation argument: MLP epochs and all hyperparameters are fixed."""
    features = protocol["features"]
    parameters = protocol["parameters"][family]
    directory.mkdir(parents=True, exist_ok=True)
    if family == "mlp":
        from tune_tactical_mlp import make_model, train_function, epoch_fit
        from state_mlp import prediction_function, predict_scaled
        tf.keras.backend.clear_session()
        gc.collect()
        scaled = schema_and_scaler(fitting, features, directory)
        candidate = {"id": "mlp100_fixed32", **parameters}
        model = make_model(candidate, features, tf, seed)
        step = train_function(model, candidate, tf)
        history = []
        for epoch in range(1, protocol["mlp_epochs"] + 1):
            loss = epoch_fit(scaled, fitting.ct_win.to_numpy(np.float32), round_weights(fitting).astype(np.float32),
                             step, epoch, seed, protocol["mlp_batch_size"])
            history.append({"epoch": epoch, "weighted_training_loss_with_l2": loss})
        model.save(directory / "model.keras")
        predict = prediction_function(model, tf, len(features))
        with np.load(directory / "state_scaler.npz") as saved:
            mean, scale = saved["mean"].copy(), saved["scale"].copy()
        function = lambda frame: predict_scaled((frame[features].to_numpy(np.float32) - mean) / scale, predict)
        write_json(directory / "training_history.json", {"epochs": history, "fixed_epochs": protocol["mlp_epochs"],
                   "seed": seed, "parameters": parameters, "model_parameters": model.count_params(), "early_stopping": False})
        return function
    model = (make_lr({"id": "fixed_lr100", **parameters}) if family == "lr" else HistGradientBoostingClassifier(**parameters))
    fit_arguments = {"classifier__sample_weight" if family == "lr" else "sample_weight": round_weights(fitting)}
    model.fit(fitting[features], fitting.ct_win, **fit_arguments)
    joblib.dump({"model": model, "features": features, "feature_source": "snapshot", "feature_set": "tactical",
                 "experiment": "fixed100", "algorithm": LABELS[family], "selected_parameters": parameters,
                 "train_demos": int(fitting.demo_sha256.nunique())}, directory / "position_model.joblib", compress=3)
    return lambda frame: model.predict_proba(frame[features])[:, list(model.classes_).index(1)]


def fit_raw_family(family, train, protocol, plan, tf=None):
    from models_100_common import predictor
    directory = OUT / family
    directory.mkdir(exist_ok=True)
    oof = np.full(len(train), np.nan)
    records = []
    started = time.monotonic()
    for spec in plan["folds"]:
        number = spec["fold"]
        fit, val = spec["fit_indices"], spec["validation_indices"]
        path = directory / f"fold_{number}"
        done = path / "complete.json"
        if done.exists():
            record = read_json(done)
            for name, expected in record["artifacts"].items():
                if digest(path / name) != expected:
                    raise ValueError("Completed fold artifact changed")
            saved = pd.read_parquet(path / "validation_predictions.parquet")
            if saved.row_index.tolist() != val:
                raise ValueError("Resumed fold rows changed")
            probability = saved.ct_probability.to_numpy()
        else:
            predict = train_model(family, train.iloc[fit], path, protocol, 42 + number, tf)
            probability = predict(train.iloc[val])
            fitting_probability = predict(train.iloc[fit])
            prediction_rows(train.iloc[val], probability, val).to_parquet(path / "validation_predictions.parquet", index=False)
            prediction_rows(train.iloc[fit], fitting_probability, fit).to_parquet(path / "train_predictions.parquet", index=False)
            record = {"fold": number, "fit_demos": spec["fit_demos"], "validation_demos": spec["validation_demos"],
                      "validation": metrics(train.iloc[val], probability), "training": metrics(train.iloc[fit], fitting_probability),
                      "artifacts": {p.name: digest(p) for p in path.iterdir() if p.is_file() and p.name != "complete.json"}}
            write_json(done, record)
        oof[val] = probability
        records.append(record)
        print(f"{family} fold{number}: accuracy={record['validation']['accuracy']:.5f} Brier={record['validation']['brier']:.5f}", flush=True)
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete OOF")
    final_done = directory / "training_complete.json"
    if final_done.exists():
        final_record = read_json(final_done)
        for name, expected in final_record["artifacts"].items():
            if digest(directory / name) != expected:
                raise ValueError("Final raw model changed")
    else:
        predict = train_model(family, train, directory, protocol, 42, tf)
        final_probability = predict(train)
        reloaded = predictor(directory, family)(train.iloc[:64])
        np.testing.assert_allclose(reloaded, final_probability[:64], rtol=0, atol=1e-6)
        prediction_rows(train, oof).to_parquet(directory / "validation_predictions.parquet", index=False)
        prediction_rows(train, final_probability).to_parquet(directory / "train_predictions.parquet", index=False)
        final_record = {"family": family, "algorithm": LABELS[family], "parameters": protocol["parameters"][family],
                        "train_demos": 76, "test_demos": 9, "dataset_demos": 100, "features": protocol["features"],
                        "fixed_epochs": protocol["mlp_epochs"] if family == "mlp" else None,
                        "validation": metrics(train, oof), "training": metrics(train, final_probability),
                        "folds": records, "elapsed_seconds": time.monotonic() - started,
                        "monitoring_inference_performed": False,
                        "artifacts": {p.name: digest(p) for p in directory.iterdir() if p.is_file() and p.name not in {"training_complete.json", "evaluation.json"}}}
        write_json(final_done, final_record)
    return final_record, oof


def fit_calibration(train, raw_oof, protocol, plan):
    from models_100_common import predictor
    folder = OUT / "calibration"
    folder.mkdir(exist_ok=True)
    if (folder / "training_complete.json").exists():
        done = read_json(folder / "training_complete.json")
        for path, expected in done["artifacts"].items():
            if digest(folder / path) != expected:
                raise ValueError("Calibrated artifact changed")
        return read_json(folder / "selection.json")
    calibrated_oof = np.full(len(train), np.nan)
    fold_results = []
    for spec in plan["folds"]:
        number = spec["fold"]
        fit, val = spec["fit_indices"], spec["validation_indices"]
        output = folder / f"fold_{number}"
        output.mkdir(exist_ok=True)
        inner_scores = np.full(len(train), np.nan)
        for inner in spec["calibration_inner"]:
            inner_dir = output / f"inner_{inner['fold']}"
            train_indices, val_indices = inner["fit_indices"], inner["validation_indices"]
            if (inner_dir / "complete.json").exists():
                record = read_json(inner_dir / "complete.json")
                for name, expected in record["artifacts"].items():
                    if digest(inner_dir / name) != expected:
                        raise ValueError("Inner calibration artifact changed")
                saved = pd.read_parquet(inner_dir / "validation_predictions.parquet")
                if saved.row_index.tolist() != val_indices:
                    raise ValueError("Inner split changed")
                inner_scores[val_indices] = saved.ct_probability.to_numpy()
            else:
                predict = train_model("lr", train.iloc[train_indices], inner_dir, protocol, 42)
                inner_scores[val_indices] = predict(train.iloc[val_indices])
                prediction_rows(train.iloc[val_indices], inner_scores[val_indices], val_indices).to_parquet(inner_dir / "validation_predictions.parquet", index=False)
                write_json(inner_dir / "complete.json", {"fit_indices": train_indices, "validation_indices": val_indices,
                    "artifacts": {p.name: digest(p) for p in inner_dir.iterdir() if p.is_file() and p.name != "complete.json"}})
        if not np.isfinite(inner_scores[fit]).all() or np.isfinite(inner_scores[val]).any():
            raise ValueError("Calibration OOF coverage/leakage failure")
        mapper = SigmoidMapper.fit(inner_scores[fit], train.iloc[fit].ct_win, round_weights(train.iloc[fit]))
        prediction_rows(train.iloc[fit], inner_scores[fit], fit).to_parquet(output / "calibration_fit_scores.parquet", index=False)
        calibrated_oof[val] = mapper.transform(raw_oof[val])
        prediction_rows(train.iloc[val], calibrated_oof[val], val).to_parquet(output / "validation_predictions.parquet", index=False)
        write_json(output / "mapper.json", asdict(mapper))
        fold_results.append({"fold": number, "baseline": metrics(train.iloc[val], raw_oof[val]),
                             "calibrated": metrics(train.iloc[val], calibrated_oof[val])})
    raw, calibrated = metrics(train, raw_oof), metrics(train, calibrated_oof)
    selected, checks = calibration_selected(raw, calibrated, fold_results)
    selection = {"selected_for_use": selected, "checks": checks, "baseline": raw, "calibrated": calibrated,
                 "folds": fold_results, "basis": "nested train76 OOF only", "monitoring_used_for_selection": False}
    write_json(folder / "selection.json", selection)
    mapper = SigmoidMapper.fit(raw_oof, train.ct_win, round_weights(train))
    original = joblib.load(OUT / "lr/position_model.joblib")
    bundle = {**original, "model": CalibratedProbabilityModel(original["model"], mapper, protocol["features"]),
              "calibration": asdict(mapper), "selected_for_use": selected, "experiment": "calibrated100"}
    joblib.dump(bundle, folder / "position_model.joblib", compress=3)
    write_json(folder / "mapper.json", asdict(mapper))
    prediction_rows(train, calibrated_oof).to_parquet(folder / "validation_predictions.parquet", index=False)
    write_json(folder / "training_complete.json", {"selected_for_use": selected, "train_demos": 76,
               "artifacts": {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob("*") if p.is_file() and p.name != "training_complete.json"}})
    return selection


def train():
    protocol = prepare_protocol()
    if (OUT / "freeze.json").exists():
        raise ValueError("All models are already frozen; do not retrain after evaluation")
    assert_old_preserved(protocol)
    states, pieces = load_dataset(protocol)
    plan = freeze_training_plan(protocol, pieces)
    train = pieces["train"]
    results, probabilities = {}, {}
    tf = None
    for family in FAMILIES:
        if family == "mlp":
            tf = get_tf()
        results[family], probabilities[family] = fit_raw_family(family, train, protocol, plan, tf)
    scores = {family: report["validation"] for family, report in results.items()}
    selected = choose_default(scores)
    write_json(OUT / "selection.json", {"default_family": selected, "basis": protocol["default_selection"], "oof": scores,
                                       "monitoring_used_for_selection": False})
    calibration = fit_calibration(train, probabilities["lr"], protocol, plan)
    registry = {"schema_version": 1, "dataset_demos": 100, "train_demos": 76, "features": protocol["features"],
                "default_model": selected + "100", "main_model_keys": [family + "100" for family in FAMILIES],
                "cohorts": plan["cohorts"], "models": {},
                "calibration": {"base_key": "lr100", "accepted": calibration["selected_for_use"],
                                "mapper_path": (OUT / "calibration/mapper.json").relative_to(ROOT).as_posix(),
                                "artifact": (OUT / "calibration/position_model.joblib").relative_to(ROOT).as_posix()}}
    for family in FAMILIES:
        registry["models"][family + "100"] = {"family": family, "label": LABELS[family] + " ·100 демо",
                    "kind": "mlp" if family == "mlp" else "joblib", "directory": (OUT / family).relative_to(ROOT).as_posix(),
                    "artifacts": [p.relative_to(ROOT).as_posix() for p in primary_artifacts(OUT / family, family)],
                    "metrics_path": (OUT / family / "evaluation.json").relative_to(ROOT).as_posix(),
                    "oof": scores[family], "parameters": protocol["parameters"][family]}
    write_json(OUT / "registry.json", registry)
    assert_plan(plan)
    assert_old_preserved(protocol)
    frozen = {p.relative_to(ROOT).as_posix(): digest(p) for p in OUT.rglob("*") if p.is_file()}
    frozen.update({p.relative_to(ROOT).as_posix(): digest(p) for p in old_primary_artifacts()})
    write_json(OUT / "freeze.json", {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
               "artifacts": frozen, "plan_sha256": digest(OUT / "plan.json"), "default_family": selected,
               "fresh_inference_performed": False, "cohorts": plan["cohorts"],
               "policy": protocol["fresh_policy"]})
    print({"status": "ALL_MODELS_FROZEN", "default": selected, "calibration_accepted": calibration["selected_for_use"]}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Freeze policy/old hyperparameters now; do not load new targets or train")
    arguments = parser.parse_args()
    with threadpool_limits(limits=4):
        if arguments.prepare:
            result = prepare_policy()
            print({"policy": str(OUT / "policy.json"), "mlp_epochs": result["mlp_epochs"], "fresh_prediction": False})
        else:
            train()
