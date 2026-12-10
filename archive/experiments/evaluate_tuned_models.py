"""Evaluate all three frozen tuned families once on both reused monitoring sets."""

import argparse
import gc
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from evaluate_stage_holdout import detailed_metrics
from event_gru_predictor import EventGRUPredictor
from state_mlp import StateMLPPredictor
from train_position_model import cohort_metrics
from tuning_common import DEFAULT_PLAN, METADATA, ROOT, digest, load_context, read_json, write_json


def baseline_predictions(base, family, monitoring9, reused5):
    directory = "event_gru" if family == "gru" else family
    first = pd.read_parquet(base / directory / "test_predictions.parquet")
    previous = pd.read_parquet(base / "monitoring_predictions.parquet")
    second = previous[previous.experiment.eq("tactical") & previous.family.eq(family)].reset_index(drop=True)
    pd.testing.assert_frame_equal(first[METADATA].reset_index(drop=True), monitoring9[METADATA], check_exact=True)
    pd.testing.assert_frame_equal(second[METADATA], reused5[METADATA], check_exact=True)
    return first.ct_probability.to_numpy(dtype=np.float64), second.ct_probability.to_numpy(dtype=np.float64)


def comparison(models):
    return {family: {"accuracy_change_pp": 100 * (models[f"tuned/{family}"]["accuracy"] - models[f"baseline/{family}"]["accuracy"]),
        "brier_change": models[f"tuned/{family}"]["brier"] - models[f"baseline/{family}"]["brier"],
        "round_weighted_brier_change": models[f"tuned/{family}"]["round_weighted_brier"] - models[f"baseline/{family}"]["round_weighted_brier"]}
        for family in ("classic", "gru", "mlp")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    args = parser.parse_args()
    context = load_context(args.plan)
    out, base = context.output_root, context.states_path.parent
    if (out / "monitoring_evaluation.json").exists():
        raise ValueError("Tuned monitoring evaluation already exists; preserve it")
    states = pd.read_parquet(context.states_path)
    monitoring9 = states[states.split.eq("test")].copy().reset_index(drop=True)
    reused5 = states[states.split.eq("holdout")].copy().reset_index(drop=True)
    combined = pd.concat([monitoring9, reused5], ignore_index=True)
    # All family decisions and final artifacts must exist before ANY tuned inference.
    definitions, frozen = [], {}
    for family, directory, variant in [("classic", "classic", "С позициями"),
        ("gru", "event_gru", "События + позиции"), ("mlp", "mlp", "С позициями")]:
        folder = out / directory
        complete = read_json(folder / "training_complete.json")
        selection = read_json(folder / "selection.json")
        if complete["plan_sha256"] != context.plan_sha256 or selection["plan_sha256"] != context.plan_sha256:
            raise ValueError("A trained family uses another tuning plan")
        if complete["selected_candidate"] != selection["selected_candidate"]:
            raise ValueError("Selected candidate changed after training")
        for filename, expected in complete["artifacts"].items():
            if digest(folder / filename) != expected:
                raise ValueError("A selected artifact changed after its completion manifest")
            frozen[(folder / filename).relative_to(ROOT).as_posix()] = expected
        frozen[(folder / "training_complete.json").relative_to(ROOT).as_posix()] = digest(folder / "training_complete.json")
        if complete["monitoring_inference_performed"] or complete["dataset_sha256"] != context.hashes["dataset_sha256"]:
            raise ValueError("Unexpected monitoring access or data mismatch in training")
        old_folder = base / directory
        old_report_path = old_folder / ("position_model_metrics.json" if family == "classic" else "metrics.json")
        old_report = read_json(old_report_path)
        for path in [old_report_path, old_folder / "test_predictions.parquet", base / "monitoring_predictions.parquet", base / "monitoring_evaluation.json"]:
            frozen[path.relative_to(ROOT).as_posix()] = digest(path)
        definitions.append({"family": family, "directory": directory, "variant": variant,
            "complete": complete, "selection": selection,
            "baseline_algorithm": old_report["models"][variant]["algorithm"]})
    old_frozen = read_json(base / "monitoring_frozen_models.json")
    for path, expected in old_frozen["artifacts"].items():
        if digest(ROOT / path) != expected:
            raise ValueError("Untuned baseline no longer matches its saved monitoring predictions")
        frozen[path] = expected
    context.assert_frozen()
    write_json(out / "monitoring_frozen_models.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": context.plan_sha256, "artifacts": frozen, "all_three_choices_frozen": True,
        "baseline_predictions_reused": True, "threshold": .5,
        "policy": "No monitoring access during candidate/epoch selection; now one combined pass per new family on both reused sets"})
    events = pd.read_parquet(context.events_path)
    events = events[events.split.isin(["test", "holdout"])]
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    models9, models5, rows9, rows5 = {}, {}, [], []
    for definition in definitions:
        family, directory, variant = definition["family"], definition["directory"], definition["variant"]
        folder = out / directory
        complete, selection = definition["complete"], definition["selection"]
        old9, old5 = baseline_predictions(base, family, monitoring9, reused5)
        if family == "classic":
            bundle = joblib.load(folder / "position_model.joblib")
            if bundle["features"] != context.features or bundle["plan_sha256"] != context.plan_sha256:
                raise ValueError("Tuned LR model schema/plan mismatch")
            p = bundle["model"].predict_proba(combined[bundle["features"]])[:, list(bundle["model"].classes_).index(1)]
            del bundle
        elif family == "gru":
            predictor = EventGRUPredictor(folder).load()
            p = predictor.predict(combined, events)
            del predictor
        else:
            predictor = StateMLPPredictor(folder).load()
            p = predictor.predict(combined)
            del predictor
        p = np.asarray(p, dtype=np.float64)
        if p.shape != (len(combined),) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError("Invalid tuned monitoring probabilities")
        new9, new5 = p[:len(monitoring9)], p[len(monitoring9):]
        for frame, old, new, results, rows in [(monitoring9, old9, new9, models9, rows9), (reused5, old5, new5, models5, rows5)]:
            for experiment, probability, algorithm in [("baseline", old, definition["baseline_algorithm"]),
                                                       ("tuned", new, complete["algorithm"])]:
                key = f"{experiment}/{family}"
                results[key] = {"experiment": experiment, "family": family, "algorithm": algorithm,
                               **detailed_metrics(frame, probability)}
                saved = frame[METADATA].copy()
                saved["experiment"], saved["family"], saved["algorithm"], saved["ct_probability"] = experiment, family, algorithm, probability
                rows.append(saved)
        saved = monitoring9[METADATA].copy()
        saved["row_index"] = np.arange(len(saved))
        saved["ct_probability"], saved["variant"], saved["algorithm"] = new9, variant, complete["algorithm"]
        saved.to_parquet(folder / "test_predictions.parquet", index=False)
        saved = reused5[METADATA].copy()
        saved["ct_probability"], saved["variant"], saved["algorithm"] = new5, variant, complete["algorithm"]
        saved.to_parquet(folder / "reused5_predictions.parquet", index=False)
        result = {**models9[f"tuned/{family}"], "validation": selection["validation"],
            "test_cohorts": cohort_metrics(monitoring9, new9),
            "selection_metric": "pooled training OOF accuracy@0.5; round-weighted Brier and plan-order tiebreak"}
        report = {"schema_version": 1, "experiment": "tuned", "feature_set": "tactical",
            "plan_sha256": context.plan_sha256, **context.hashes, **context.counts,
            "data_file": context.states_path.relative_to(ROOT).as_posix(), "state_features": context.features,
            "features": {variant: context.features}, "snapshot_keys_sha256": context.all_keys_sha256,
            "test_snapshot_keys_sha256": context.test_keys_sha256, "holdout_reused": True, "reserved_holdout": context.reserved,
            "selected_candidate": selection["selected_candidate"], "selected_parameters": selection["selected_parameters"],
            "validation_candidates": selection["validation_candidates"], "models": {variant: result},
            "reused5_metrics": models5[f"tuned/{family}"], "training": complete["training"],
            "evaluation": {"selection": "train-only pooled OOF accuracy; fixed threshold0.5",
                "monitoring_used_for_selection": False, "monitoring_sets": "9 monitoring + 5 previously viewed monitoring demos",
                "monitoring_inference_performed_after_freeze": True,
                "limitation": "Exploratory tuning after prior monitoring inspection; no new independent holdout claim"}}
        write_json(folder / ("position_model_metrics.json" if family == "classic" else "metrics.json"), report)
        print(f"Tuned {family}: 9-demo accuracy={result['accuracy']:.6f}, Brier={result['brier']:.6f}; 5-demo accuracy={models5[f'tuned/{family}']['accuracy']:.6f}", flush=True)
        tf.keras.backend.clear_session()
        gc.collect()
    context.assert_frozen()
    for path, expected in frozen.items():
        if digest(ROOT / path) != expected:
            raise ValueError("A frozen artifact changed during tuning evaluation")
    pd.concat(rows9, ignore_index=True).to_parquet(out / "monitoring9_predictions.parquet", index=False)
    pd.concat(rows5, ignore_index=True).to_parquet(out / "monitoring_predictions.parquet", index=False)
    report = {"schema_version": 1, "experiment": "tuned", "plan_sha256": context.plan_sha256, **context.hashes,
        "monitoring_demos": 5, "monitoring_states": len(reused5), "monitoring_rounds": context.reserved["rounds"],
        "monitoring9_demos": 9, "monitoring9_states": len(monitoring9),
        "previously_evaluated": True, "fresh_holdout": False, "holdout_reused": True,
        "monitoring_used_for_selection": False, "baseline_predictions_reused": True, "threshold": .5,
        "models": models5, "comparison": comparison(models5), "monitoring9_models": models9,
        "monitoring9_comparison": comparison(models9), "frozen_artifacts": frozen,
        "evaluation": "All three selected final families frozen before a single combined inference on9+5; old baseline probabilities reused",
        "limitation": "Both sets are reused monitoring; fresh confirmation remains necessary"}
    write_json(out / "monitoring_evaluation.json", report)
    print({"monitoring9_comparison": report["monitoring9_comparison"], "reused5_comparison": report["comparison"]}, flush=True)


if __name__ == "__main__":
    main()
