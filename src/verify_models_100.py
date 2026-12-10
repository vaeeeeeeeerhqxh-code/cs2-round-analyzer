"""Audit saved 100-demo fits and scores; fresh10 metrics use saved predictions only."""

from dataclasses import asdict
import os

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_models_100 import assert_frozen, definitions
from models_100_common import (OUT, FAMILIES, COHORT_KEYS, prepare_protocol, assert_old_preserved, load_dataset,
                              predictor, metrics, choose_default)
from probability_calibration import SigmoidMapper, calibration_selected
from tuning_common import read_json, write_json, digest, METADATA, round_weights


def verify_preprocessing(directory, family, frame, features, parameters):
    if family == "mlp":
        data = frame[features].to_numpy(np.float32)
        mean = data.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = data.std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale < 1e-6] = 1
        with np.load(directory / "state_scaler.npz") as saved:
            np.testing.assert_array_equal(saved["mean"], mean)
            np.testing.assert_array_equal(saved["scale"], scale)
        history = read_json(directory / "training_history.json")
        assert history["fixed_epochs"] == 4 and len(history["epochs"]) == 4 and not history["early_stopping"]
        assert history["parameters"] == parameters
        dimensions = [len(features), *parameters["widths"], 1]
        assert history["model_parameters"] == sum((a + 1) * b for a, b in zip(dimensions, dimensions[1:]))
    elif family == "lr":
        model = joblib.load(directory / "position_model.joblib")["model"]
        x = frame[features].to_numpy(float)
        np.testing.assert_allclose(model.named_steps["imputer"].statistics_, np.median(x, axis=0), rtol=0, atol=1e-9)
        np.testing.assert_allclose(model.named_steps["scaler"].mean_, x.mean(axis=0), rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(model.named_steps["scaler"].var_, x.var(axis=0), rtol=1e-10, atol=1e-9)
        for name, value in parameters.items():
            assert model.named_steps["classifier"].get_params()[name] == value
    else:
        model = joblib.load(directory / "position_model.joblib")["model"]
        for name, value in parameters.items():
            assert model.get_params()[name] == value


def verify():
    protocol = prepare_protocol()
    plan, freeze = read_json(OUT / "plan.json"), read_json(OUT / "freeze.json")
    assert_frozen(freeze)
    assert_old_preserved(protocol)
    _, pieces = load_dataset(protocol)
    train, features = pieces["train"], protocol["features"]
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.experimental.enable_op_determinism()
    scores, oof_by_family = {}, {}
    checked_models = 0
    for family in FAMILIES:
        oof, seen = np.full(len(train), np.nan), np.zeros(len(train), dtype=int)
        for spec in plan["folds"]:
            fit, val = spec["fit_indices"], spec["validation_indices"]
            assert set(fit).isdisjoint(val) and set(fit) | set(val) == set(range(len(train)))
            assert set(spec["fit_demos"]).isdisjoint(spec["validation_demos"])
            assert sorted(train.iloc[fit].demo_sha256.unique()) == spec["fit_demos"]
            assert sorted(train.iloc[val].demo_sha256.unique()) == spec["validation_demos"]
            folder = OUT / family / f"fold_{spec['fold']}"
            verify_preprocessing(folder, family, train.iloc[fit], features, protocol["parameters"][family])
            predict = predictor(folder, family)
            actual = predict(train.iloc[val])
            saved = pd.read_parquet(folder / "validation_predictions.parquet")
            assert saved.row_index.tolist() == val
            pd.testing.assert_frame_equal(saved[METADATA].reset_index(drop=True), train.iloc[val][METADATA].reset_index(drop=True), check_exact=True)
            np.testing.assert_allclose(saved.ct_probability, actual, rtol=0, atol=1e-6)
            fitting = pd.read_parquet(folder / "train_predictions.parquet")
            assert fitting.row_index.tolist() == fit
            np.testing.assert_allclose(fitting.ct_probability, predict(train.iloc[fit]), rtol=0, atol=1e-6)
            oof[val], seen[val] = saved.ct_probability.to_numpy(), seen[val] + 1
            checked_models += 1
        assert np.all(seen == 1)
        scores[family] = metrics(train, oof)
        assert scores[family] == read_json(OUT / family / "training_complete.json")["validation"]
        verify_preprocessing(OUT / family, family, train, features, protocol["parameters"][family])
        actual = predictor(OUT / family, family)(train)
        saved = pd.read_parquet(OUT / family / "train_predictions.parquet")
        np.testing.assert_allclose(saved.ct_probability, actual, rtol=0, atol=1e-6)
        checked_models += 1
        oof_by_family[family] = oof
    selection = read_json(OUT / "selection.json")
    assert choose_default(scores) == selection["default_family"] == freeze["default_family"]
    calibrated_oof = np.full(len(train), np.nan)
    calibration_fold_results = []
    for spec in plan["folds"]:
        fit, val = spec["fit_indices"], spec["validation_indices"]
        folder = OUT / "calibration" / f"fold_{spec['fold']}"
        inner_oof, seen = np.full(len(train), np.nan), np.zeros(len(train), dtype=int)
        for inner in spec["calibration_inner"]:
            f, v = inner["fit_indices"], inner["validation_indices"]
            assert set(f).isdisjoint(v) and set(f) | set(v) == set(fit)
            assert set(f).isdisjoint(val) and set(v).isdisjoint(val)
            assert set(train.iloc[f].demo_sha256).isdisjoint(train.iloc[v].demo_sha256)
            directory = folder / f"inner_{inner['fold']}"
            verify_preprocessing(directory, "lr", train.iloc[f], features, protocol["parameters"]["lr"])
            inner_oof[v] = predictor(directory, "lr")(train.iloc[v])
            seen[v] += 1
            checked_models += 1
        assert np.all(seen[fit] == 1) and np.all(seen[val] == 0)
        saved_inner = pd.read_parquet(folder / "calibration_fit_scores.parquet")
        assert saved_inner.row_index.tolist() == fit
        np.testing.assert_allclose(saved_inner.ct_probability, inner_oof[fit], rtol=0, atol=1e-12)
        mapper = SigmoidMapper.fit(inner_oof[fit], train.iloc[fit].ct_win, round_weights(train.iloc[fit]))
        assert asdict(mapper) == read_json(folder / "mapper.json")
        calibrated_oof[val] = mapper.transform(oof_by_family["lr"][val])
        saved = pd.read_parquet(folder / "validation_predictions.parquet")
        np.testing.assert_allclose(saved.ct_probability, calibrated_oof[val], rtol=0, atol=1e-12)
        calibration_fold_results.append({"baseline": metrics(train.iloc[val], oof_by_family["lr"][val]),
                                         "calibrated": metrics(train.iloc[val], calibrated_oof[val])})
    calibrated = metrics(train, calibrated_oof)
    accepted, checks = calibration_selected(scores["lr"], calibrated, calibration_fold_results)
    calibration = read_json(OUT / "calibration/selection.json")
    assert accepted == calibration["selected_for_use"] and checks == calibration["checks"]
    assert calibrated == calibration["calibrated"]
    mapper = SigmoidMapper.fit(oof_by_family["lr"], train.ct_win, round_weights(train))
    assert asdict(mapper) == read_json(OUT / "calibration/mapper.json")
    raw = predictor(OUT / "lr", "lr")(train)
    np.testing.assert_allclose(predictor(OUT / "calibration", "lr")(train), mapper.transform(raw), rtol=0, atol=1e-12)

    comparison = read_json(OUT / "comparison.json")
    complete = read_json(OUT / "evaluation/complete.json")
    assert complete["freeze_sha256"] == digest(OUT / "freeze.json")
    assert complete["comparison_sha256"] == digest(OUT / "comparison.json")
    assert not complete["refitting_performed"] and not comparison["fresh_holdout_used_for_selection"]
    assert comparison["default_model"] == freeze["default_family"] + "100"
    assert read_json(OUT / "evaluation/started.json")["started_utc"] >= freeze["created_utc"]
    for path, expected in complete["files"].items():
        assert digest(OUT / path) == expected
    for cohort in COHORT_KEYS:
        for name, definition in definitions().items():
            saved = pd.read_parquet(OUT / "evaluation" / cohort / f"{name}.parquet")
            pd.testing.assert_frame_equal(saved[METADATA], pieces[cohort][METADATA], check_exact=True)
            assert metrics(pieces[cohort], saved.ct_probability) == comparison["cohorts"][cohort][name]
            if cohort != "fresh10":
                # The fresh test is NOT inferred again. Its saved outputs are audited.
                actual = predictor(definition["directory"], definition["family"])(pieces[cohort])
                np.testing.assert_allclose(actual, saved.ct_probability, rtol=0, atol=1e-6)
    assert_frozen(freeze)
    assert_old_preserved(protocol)
    result = {"passed": True, "freeze_sha256": digest(OUT / "freeze.json"),
              "comparison_sha256": digest(OUT / "comparison.json"),
              "saved_fit_models_checked": checked_models, "raw_models": 18, "inner_lr_models": 25,
              "oof_states_per_raw_model": len(train), "all_demo_partitions_disjoint": True,
              "fit_only_preprocessing_verified": True, "mlp_epochs_fixed_at_four": True,
              "default_selection_reconstructed_without_controls": True, "calibration_selection_reconstructed": True,
              "all_saved_evaluation_metrics_recomputed": True, "fresh_prediction_rerun": False,
              "fresh_metrics_checked_from_saved_predictions_only": True, "fresh10_demos": 10,
              "preserved_70_files": len(protocol["preserved_70_artifacts"]), "old_history_prefix_unchanged": True,
              "new_base_fits_during_verification": 0, "sigmoid_refits_on_training_only": 6,
              "limitations": protocol["limitations"]}
    write_json(OUT / "verification.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        verify()
