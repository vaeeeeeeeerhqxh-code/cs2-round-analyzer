"""One frozen-model comparison on unchanged9/5 and the newly reserved10 demos."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from models_100_common import (ROOT, OUT, OLD_DIRS, CALIBRATION_70, FAMILIES, LABELS, COHORT_KEYS,
    prepare_protocol, assert_old_preserved, load_dataset, predictor, metrics)
from tuning_common import read_json, digest, prediction_rows, METADATA
from project_paths import frozen_input


def write_json(path, value):
    """Publish an evaluation marker only after its complete JSON reaches disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def assert_frozen(freeze):
    for relative, expected in freeze["artifacts"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError("An artifact changed after all models were frozen: " + relative)
    plan = read_json(OUT / "plan.json")
    if digest(OUT / "plan.json") != freeze["plan_sha256"]:
        raise ValueError("The frozen training plan changed")
    for relative, expected in plan["inputs"].items():
        if digest(frozen_input(ROOT, relative)) != expected:
            raise ValueError("A frozen data or implementation input changed: " + relative)


def definitions():
    result = {}
    for size, directories in [(70, OLD_DIRS), (100, {family: OUT / family for family in FAMILIES})]:
        for family in FAMILIES:
            result[f"{family}{size}"] = {"family": family, "size": size, "directory": directories[family], "calibrated": False}
    result["lr70_calibrated"] = {"family": "lr", "size": 70, "directory": CALIBRATION_70, "calibrated": True}
    result["lr100_calibrated"] = {"family": "lr", "size": 100, "directory": OUT / "calibration", "calibrated": True}
    return result


def evaluate_once():
    comparison_path = OUT / "comparison.json"
    complete_path = OUT / "evaluation/complete.json"
    if complete_path.exists():
        raise ValueError("The frozen evaluation is already complete. Use verify_models_100.py; do not reselect or refit.")
    protocol = prepare_protocol()
    freeze = read_json(OUT / "freeze.json")
    assert_frozen(freeze)
    assert_old_preserved(protocol)
    _, pieces = load_dataset(protocol)
    output = OUT / "evaluation"
    output.mkdir(exist_ok=True)
    variants = definitions()
    all_cached = all((output / cohort / f"{name}.json").is_file() for name in variants for cohort in COHORT_KEYS)
    saved_comparison = read_json(comparison_path) if comparison_path.exists() else None
    if saved_comparison is not None and not all_cached:
        raise ValueError("Finalization requires all completed prediction caches; no fresh re-inference is permitted")
    started = output / "started.json"
    if started.exists():
        record = read_json(started)
        if record["freeze_sha256"] != digest(OUT / "freeze.json"):
            raise ValueError("Cannot resume evaluation with changed models")
    else:
        write_json(started, {"started_utc": datetime.now(timezone.utc).isoformat(), "freeze_sha256": digest(OUT / "freeze.json"),
                            "fresh_policy": "Only the already-frozen predictors run; no training, selection or threshold change.",
                            "fresh_demo_sha256": freeze["cohorts"]["fresh10"]["demo_sha256"]})
    if not all_cached:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        tf.config.threading.set_inter_op_parallelism_threads(2)
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.experimental.enable_op_determinism()
    result = {"schema_version": 1, "dataset_demos": 100, "train_demos": 76, "features": len(protocol["features"]),
              "default_model": freeze["default_family"] + "100", "selection_basis": "raw100 train OOF only; frozen before any control/fresh inference",
              "threshold": .5, "counts": freeze["cohorts"], "cohorts": {key: {} for key in COHORT_KEYS},
              "fresh_holdout_used_for_selection": False, "monitoring_used_for_selection": False,
              "fresh_evaluation_started_utc": read_json(started)["started_utc"], "limitations": protocol["limitations"],
              "calibration_accepted_70": read_json(CALIBRATION_70 / "selection.json")["selected_for_use"],
              "calibration_accepted_100": read_json(OUT / "calibration/selection.json")["selected_for_use"]}
    for name, item in variants.items():
        predict = None
        for cohort in COHORT_KEYS:
            frame = pieces[cohort]
            folder = output / cohort
            folder.mkdir(exist_ok=True)
            saved_path, complete_path = folder / f"{name}.parquet", folder / f"{name}.json"
            if complete_path.exists():
                cached = read_json(complete_path)
                if cached["freeze_sha256"] != digest(OUT / "freeze.json") or cached["prediction_sha256"] != digest(saved_path):
                    raise ValueError("Completed inference cache changed")
                saved = pd.read_parquet(saved_path)
                pd.testing.assert_frame_equal(saved[METADATA], frame[METADATA], check_exact=True)
                probability = saved.ct_probability.to_numpy()
            else:
                if predict is None:
                    predict = predictor(item["directory"], item["family"])
                probability = predict(frame)
                prediction_rows(frame, probability).to_parquet(saved_path, index=False)
                write_json(complete_path, {"freeze_sha256": digest(OUT / "freeze.json"), "prediction_sha256": digest(saved_path),
                           "metrics": metrics(frame, probability)})
            if item["size"] == 70 and not item["calibrated"] and cohort != "fresh10":
                old = pd.read_parquet(item["directory"] / ("test_predictions.parquet" if cohort == "control9" else "reused5_predictions.parquet"))
                pd.testing.assert_frame_equal(old[METADATA], frame[METADATA], check_exact=True)
                np.testing.assert_allclose(probability, old.ct_probability, rtol=0, atol=1e-6)
            result["cohorts"][cohort][name] = metrics(frame, probability)
            print(f"{cohort}/{name}: accuracy={result['cohorts'][cohort][name]['accuracy']:.5f} Brier={result['cohorts'][cohort][name]['brier']:.5f}", flush=True)
    result["oof100"] = {family: read_json(OUT / family / "training_complete.json")["validation"] for family in FAMILIES}
    result["oof100_lr_calibrated"] = read_json(OUT / "calibration/selection.json")["calibrated"]
    result["completed_utc"] = saved_comparison["completed_utc"] if saved_comparison is not None else datetime.now(timezone.utc).isoformat()
    if saved_comparison is not None and result != saved_comparison:
        raise ValueError("Completed prediction caches disagree with the saved comparison")
    assert_frozen(freeze)
    assert_old_preserved(protocol)
    for family in FAMILIES:
        write_json(OUT / family / "evaluation.json", {"algorithm": LABELS[family], "dataset_demos": 100, "train_demos": 76,
                   "test_demos": 9, "fresh_holdout_demos": 10, "features": protocol["features"],
                   "parameters": protocol["parameters"][family], "validation": result["oof100"][family],
                   "cohorts": {key: result["cohorts"][key][family + "100"] for key in COHORT_KEYS},
                   "fresh_holdout_used_for_selection": False})
    write_json(OUT / "calibration/evaluation.json", {"dataset_demos": 100, "train_demos": 76,
               "selected_for_use": result["calibration_accepted_100"], "validation": result["oof100_lr_calibrated"],
               "cohorts": {key: result["cohorts"][key]["lr100_calibrated"] for key in COHORT_KEYS},
               "fresh_holdout_used_for_selection": False})
    if saved_comparison is None:
        write_json(comparison_path, result)
    write_json(output / "complete.json", {"freeze_sha256": digest(OUT / "freeze.json"),
               "comparison_sha256": digest(comparison_path), "models": list(variants),
               "fresh_inference_completed": True, "refitting_performed": False,
               "files": {p.relative_to(OUT).as_posix(): digest(p) for p in output.rglob("*") if p.is_file() and p.name != "complete.json"}})


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        evaluate_once()
