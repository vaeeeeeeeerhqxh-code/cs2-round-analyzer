"""Reconstruct nested calibration predictions from saved models, without LR fits."""

from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from calibrate_probabilities import OUT, OLD, assert_preserved, score
from probability_calibration import SigmoidMapper, calibration_selected
from tuning_common import load_context, read_json, write_json, digest, METADATA, round_weights


def verify():
    context = load_context()
    plan = read_json(OUT / "plan.json")
    comparison = read_json(OUT / "comparison.json")
    complete = read_json(OUT / "training_complete.json")
    assert_preserved(plan["preserved_sources"])
    for relative, expected in complete["artifacts"].items():
        if digest(OUT / relative) != expected:
            raise AssertionError("Saved calibration artifact changed: " + relative)
    train, features = context.train, context.features
    seen = np.zeros(len(train), dtype=int)
    raw_oof, calibrated_oof = np.full(len(train), np.nan), np.full(len(train), np.nan)
    records = []
    checked_models = 0

    def check_preprocessing(model, fit_frame):
        expected = fit_frame[features].to_numpy(float)
        imputer = model.named_steps["imputer"]
        scaler = model.named_steps["scaler"]
        np.testing.assert_allclose(imputer.statistics_, np.median(expected, axis=0), atol=1e-10)
        np.testing.assert_allclose(scaler.mean_, expected.mean(axis=0), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(scaler.var_, expected.var(axis=0), rtol=1e-10, atol=1e-10)
        classifier = model.named_steps["classifier"]
        for key, value in plan["selected_base_parameters"].items():
            assert classifier.get_params()[key] == value

    for outer in plan["folds"]:
        fit, val = np.array(outer["fit_row_indices"]), np.array(outer["validation_row_indices"])
        assert set(fit).isdisjoint(val)
        assert set(fit) | set(val) == set(range(len(train)))
        assert set(outer["fit_demos"]).isdisjoint(outer["validation_demos"])
        assert sorted(train.iloc[fit].demo_filename.unique()) == outer["fit_demos"]
        assert sorted(train.iloc[val].demo_filename.unique()) == outer["validation_demos"]
        folder = OUT / f"fold_{outer['fold']}"
        inner_scores, inner_seen = np.full(len(train), np.nan), np.zeros(len(train), dtype=int)
        for inner in outer["inner"]:
            inner_fit, inner_val = inner["fit_row_indices"], inner["validation_row_indices"]
            assert set(inner_fit).isdisjoint(inner_val)
            assert set(inner_fit) | set(inner_val) == set(fit)
            assert set(inner_fit).isdisjoint(val) and set(inner_val).isdisjoint(val)
            assert set(inner["fit_demos"]).isdisjoint(inner["validation_demos"])
            assert sorted(train.iloc[inner_fit].demo_filename.unique()) == inner["fit_demos"]
            assert sorted(train.iloc[inner_val].demo_filename.unique()) == inner["validation_demos"]
            model = joblib.load(folder / f"inner_{inner['fold']}.joblib")
            check_preprocessing(model, train.iloc[inner_fit])
            checked_models += 1
            inner_scores[inner_val] = model.predict_proba(train.iloc[inner_val][features])[:, list(model.classes_).index(1)]
            inner_seen[inner_val] += 1
        assert np.all(inner_seen[fit] == 1) and np.all(inner_seen[val] == 0)
        saved_inner = pd.read_parquet(folder / "calibration_fit_scores.parquet")
        assert saved_inner.row_index.tolist() == fit.tolist()
        pd.testing.assert_frame_equal(saved_inner[METADATA].reset_index(drop=True), train.iloc[fit][METADATA].reset_index(drop=True))
        np.testing.assert_allclose(inner_scores[fit], saved_inner.ct_probability, rtol=0, atol=1e-12)
        fitted_mapper = SigmoidMapper.fit(inner_scores[fit], train.iloc[fit].ct_win, round_weights(train.iloc[fit]))
        saved_mapper = read_json(folder / "mapper.json")
        np.testing.assert_allclose([fitted_mapper.slope, fitted_mapper.intercept], [saved_mapper["slope"], saved_mapper["intercept"]], rtol=0, atol=1e-10)
        base_model = joblib.load(folder / "base_model.joblib")
        check_preprocessing(base_model, train.iloc[fit])
        checked_models += 1
        raw = base_model.predict_proba(train.iloc[val][features])[:, list(base_model.classes_).index(1)]
        calibrated = fitted_mapper.transform(raw)
        saved = pd.read_parquet(folder / "validation_predictions.parquet")
        assert saved.row_index.tolist() == val.tolist()
        np.testing.assert_allclose(raw, saved.raw_probability, rtol=0, atol=1e-12)
        np.testing.assert_allclose(calibrated, saved.calibrated_probability, rtol=0, atol=1e-12)
        seen[val] += 1
        raw_oof[val], calibrated_oof[val] = raw, calibrated
        records.append({"baseline": score(train.iloc[val], raw), "calibrated": score(train.iloc[val], calibrated)})
    assert np.all(seen == 1)
    candidate, baseline = score(train, calibrated_oof), score(train, raw_oof)
    assert candidate == comparison["oof"]["calibrated"]
    assert baseline == comparison["oof"]["baseline"]
    selected, checks = calibration_selected(baseline, candidate, records)
    assert selected == comparison["selected_for_use"] and checks == comparison["selection"]
    final_mapper = SigmoidMapper.fit(raw_oof, train.ct_win, round_weights(train))
    assert asdict(final_mapper) == read_json(OUT / "mapper.json")
    wrapper = joblib.load(OUT / "position_model.joblib")["model"]
    old_model = joblib.load(OLD / "position_model.joblib")["model"]
    all_states = pd.read_parquet(context.states_path)
    np.testing.assert_array_equal(wrapper.base_model.predict_proba(all_states[features]), old_model.predict_proba(all_states[features]))
    for split, key, filename in [("test", "control9", "test_predictions.parquet"), ("holdout", "control5", "reused5_predictions.parquet")]:
        frame = all_states[all_states.split.eq(split)].reset_index(drop=True)
        saved = pd.read_parquet(OUT / filename)
        pd.testing.assert_frame_equal(frame[METADATA], saved[METADATA], check_exact=True)
        actual = wrapper.predict_proba(frame[features])[:, 1]
        np.testing.assert_array_equal(actual, saved.calibrated_probability)
        assert score(frame, actual) == comparison[key]["calibrated"]
    assert_preserved(plan["preserved_sources"])
    result = {"passed": True, "outer_folds": 5, "inner_folds": 25, "saved_lr_models_checked": checked_models,
              "preprocessing_fit_partitions_verified": True, "all_nested_demo_partitions_disjoint": True,
              "all_oof_states_reconstructed": len(train), "raw_base_predictor_unchanged_on_all_states": len(all_states),
              "control_predictions_and_metrics_reconstructed": True, "selection_train_only_reconstructed": True,
              "preserved_source_files": len(plan["preserved_sources"]), "new_lr_fits": 0,
              "sigmoid_refits_for_verification": 6, "selected_for_use": selected,
              "limitations": plan["limitations"]}
    write_json(OUT / "verification.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        verify()
