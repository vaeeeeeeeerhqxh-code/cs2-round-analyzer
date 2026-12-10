"""Score only the frozen selected HGB; reuse all six earlier monitoring vectors."""

from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_stage_holdout import detailed_metrics
from train_position_model import cohort_metrics
from tuning_common import METADATA, ROOT, digest, load_context, read_json, write_json

PLAN = ROOT / "hgb_plan.json"


def baseline_scores(table, expected):
    results, rows = {}, []
    for experiment in ("baseline", "tuned"):
        for family in ("classic", "gru", "mlp"):
            frame = table[table.experiment.eq(experiment) & table.family.eq(family)].reset_index(drop=True)
            pd.testing.assert_frame_equal(frame[METADATA], expected[METADATA], check_exact=True)
            algorithm = frame.algorithm.iloc[0]
            probability = frame.ct_probability.to_numpy(dtype=np.float64)
            results[f"{experiment}/{family}"] = {"experiment": experiment, "family": family,
                "algorithm": algorithm, **detailed_metrics(expected, probability)}
            rows.append(frame)
    return results, rows


def main():
    context, plan, plan_sha = load_context(), read_json(PLAN), digest(PLAN)
    out, previous = ROOT / plan["output_dir"], context.output_root
    if (out / "monitoring_evaluation.json").exists():
        raise ValueError("HGB monitoring evaluation already exists; preserve it")
    complete, selection = read_json(out / "training_complete.json"), read_json(out / "selection.json")
    if (complete["plan_sha256"] != plan_sha or selection["plan_sha256"] != plan_sha
            or complete["monitoring_inference_performed"] or selection["monitoring_used_for_selection"]
            or complete["selected_candidate"] != selection["selected_candidate"]):
        raise ValueError("HGB final model/selection was not frozen correctly")
    frozen = {}
    for filename, expected in complete["artifacts"].items():
        path = out / filename
        if digest(path) != expected:
            raise ValueError("Selected HGB artifact changed after training")
        frozen[path.relative_to(ROOT).as_posix()] = expected
    for path in [PLAN, out / "training_complete.json", previous / "monitoring_evaluation.json",
                 previous / "monitoring9_predictions.parquet", previous / "monitoring_predictions.parquet"]:
        frozen[path.relative_to(ROOT).as_posix()] = digest(path)
    for path, expected in read_json(previous / "monitoring_frozen_models.json")["artifacts"].items():
        if digest(ROOT / path) != expected:
            raise ValueError("Previous frozen models no longer match their saved predictions")
        frozen[path] = expected
    context.assert_frozen()
    states = pd.read_parquet(context.states_path)
    monitoring9 = states[states.split.eq("test")].copy().reset_index(drop=True)
    monitoring5 = states[states.split.eq("holdout")].copy().reset_index(drop=True)
    old9 = pd.read_parquet(previous / "monitoring9_predictions.parquet")
    old5 = pd.read_parquet(previous / "monitoring_predictions.parquet")
    models9, rows9 = baseline_scores(old9, monitoring9)
    models5, rows5 = baseline_scores(old5, monitoring5)
    write_json(out / "monitoring_frozen_models.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": plan_sha, "artifacts": frozen, "selected_hgb_frozen_before_monitoring": True,
        "baseline_predictions_reused": True, "threshold": .5})
    # This is the only HGB inference on either monitoring set; no candidate tests.
    bundle = joblib.load(out / "position_model.joblib")
    if bundle["features"] != context.features or bundle["plan_sha256"] != plan_sha:
        raise ValueError("Selected HGB feature/plan mismatch")
    combined = pd.concat([monitoring9, monitoring5], ignore_index=True)
    probability = bundle["model"].predict_proba(combined[context.features])[:, list(bundle["model"].classes_).index(1)]
    probability = np.asarray(probability, dtype=np.float64)
    if probability.shape != (len(combined),) or not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Invalid selected HGB probabilities")
    p9, p5 = probability[:len(monitoring9)], probability[len(monitoring9):]
    for frame, p, results, rows in [(monitoring9, p9, models9, rows9), (monitoring5, p5, models5, rows5)]:
        results["hgb"] = {"experiment": "hgb", "family": "hgb", "algorithm": "HistGradientBoosting",
                          **detailed_metrics(frame, p)}
        saved = frame[METADATA].copy()
        saved["experiment"], saved["family"], saved["algorithm"], saved["ct_probability"] = "hgb", "hgb", "HistGradientBoosting", p
        rows.append(saved)
    saved = monitoring9[METADATA].copy()
    saved["row_index"] = np.arange(len(saved))
    saved["ct_probability"], saved["variant"], saved["algorithm"] = p9, "С позициями", "HistGradientBoosting"
    saved.to_parquet(out / "test_predictions.parquet", index=False)
    saved = monitoring5[METADATA].copy()
    saved["ct_probability"], saved["variant"], saved["algorithm"] = p5, "С позициями", "HistGradientBoosting"
    saved.to_parquet(out / "reused5_predictions.parquet", index=False)
    report = {"schema_version": 1, "experiment": "hgb", "feature_set": "tactical", "tuning": True,
        "plan_sha256": plan_sha, "source_tuning_plan_sha256": context.plan_sha256, **context.hashes, **context.counts,
        "data_file": context.states_path.relative_to(ROOT).as_posix(), "features": {"С позициями": context.features},
        "state_features": context.features, "selected_candidate": selection["selected_candidate"],
        "selected_parameters": selection["selected_parameters"], "validation_candidates": selection["validation_candidates"],
        "models": {"С позициями": {**models9["hgb"], "validation": selection["validation"],
            "selection_metric": "pooled training OOF accuracy@0.5; then round-weighted Brier; then plan order",
            "test_cohorts": cohort_metrics(monitoring9, p9)}},
        "reused5_metrics": models5["hgb"], "holdout_reused": True, "reserved_holdout": context.reserved,
        "snapshot_keys_sha256": context.all_keys_sha256, "test_snapshot_keys_sha256": context.test_keys_sha256,
        "training": complete["training"], "evaluation": {"monitoring_used_for_selection": False,
            "both_sets_previously_viewed": True, "limitation": "Exploratory monitoring only; no fresh holdout claim"}}
    write_json(out / "position_model_metrics.json", report)
    comparison = {}
    for label, models in [("monitoring9", models9), ("reused5", models5)]:
        comparison[label] = {key: {"accuracy_change_pp": 100 * (models["hgb"]["accuracy"] - row["accuracy"]),
            "brier_change": models["hgb"]["brier"] - row["brier"]} for key, row in models.items() if key != "hgb"}
    context.assert_frozen()
    if digest(PLAN) != plan_sha:
        raise ValueError("HGB plan changed during monitoring")
    for path, expected in frozen.items():
        if digest(ROOT / path) != expected:
            raise ValueError("A frozen artifact changed during HGB evaluation")
    pd.concat(rows9, ignore_index=True).to_parquet(out / "monitoring9_predictions.parquet", index=False)
    pd.concat(rows5, ignore_index=True).to_parquet(out / "monitoring_predictions.parquet", index=False)
    write_json(out / "monitoring_evaluation.json", {"schema_version": 1, "experiment": "hgb", "plan_sha256": plan_sha,
        **context.hashes, "models": models5, "monitoring9_models": models9, "comparison": comparison,
        "monitoring_demos": 5, "monitoring_states": len(monitoring5), "monitoring_rounds": context.reserved["rounds"],
        "monitoring9_demos": 9, "monitoring9_states": len(monitoring9), "threshold": .5,
        "previously_evaluated": True, "fresh_holdout": False, "holdout_reused": True,
        "monitoring_used_for_selection": False, "baseline_predictions_reused": True, "frozen_artifacts": frozen,
        "evaluation": "Only the selected frozen HGB predicts9+5; all six earlier prediction vectors reused unchanged"})
    print({"selected_candidate": selection["selected_candidate"], "selected_parameters": selection["selected_parameters"],
        "monitoring9": {k: models9["hgb"][k] for k in ["accuracy", "brier", "round_weighted_accuracy", "round_weighted_brier"]},
        "reused5": {k: models5["hgb"][k] for k in ["accuracy", "brier", "round_weighted_accuracy", "round_weighted_brier"]}}, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
