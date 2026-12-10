"""Fit the preregistered 18 HGB candidates using only whole-demo training CV."""

import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from tuning_common import (ROOT, candidate_parameters, digest, evaluate, load_context, prediction_rows,
    read_json, round_weights, select_candidate, write_json)

PLAN = ROOT / "hgb_plan.json"
ALGORITHM = "HistGradientBoosting"


def main():
    context, plan, plan_sha = load_context(), read_json(PLAN), digest(PLAN)
    if plan["source_tuning_plan_sha256"] != context.plan_sha256 or plan["features"] != context.features:
        raise ValueError("HGB plan and frozen tactical source differ")
    out = ROOT / plan["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "training_complete.json").exists():
        raise ValueError("Completed HGB experiment exists; preserve it")
    protocol = {"schema_version": 1, "experiment": "hgb", "feature_set": "tactical", "tuning": True,
        "plan_sha256": plan_sha, "source_tuning_plan_sha256": context.plan_sha256, **context.hashes,
        "features": context.features, "candidates": plan["candidates"], "training": plan["training"],
        "evaluation": plan["evaluation"], "train_demo_sha256": sorted(context.train.demo_sha256.unique()),
        "test_demo_sha256": context.test_demo_sha256, "reserved_holdout": context.reserved,
        "monitoring_inference_performed": False, "runtime": {"sklearn": sklearn.__version__, "numpy": np.__version__}}
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError("Frozen HGB family protocol changed")
    write_json(protocol_path, protocol)
    train, features, splits = context.train, context.features, context.splits()
    results, oofs, started = {}, {}, time.monotonic()
    for order, candidate in enumerate(plan["candidates"]):
        directory = out / "candidates" / candidate["id"]
        directory.mkdir(parents=True, exist_ok=True)
        probability, folds = np.full(len(train), np.nan), []
        for fold, (fit, val) in enumerate(splits, 1):
            context.assert_frozen()
            if digest(PLAN) != plan_sha:
                raise ValueError("HGB grid changed after fitting started")
            folder = directory / f"fold_{fold}"
            folder.mkdir(exist_ok=True)
            fitting, validating = train.iloc[fit], train.iloc[val]
            fit_names, val_names = set(fitting.demo_filename), set(validating.demo_filename)
            assert fit_names.isdisjoint(val_names)
            history_path, checkpoint = folder / "history.json", folder / "validation_predictions.parquet"
            if history_path.exists() and checkpoint.exists() and (folder / "model.joblib").exists():
                record, saved = read_json(history_path), pd.read_parquet(checkpoint)
                if saved.row_index.tolist() != val.tolist():
                    raise ValueError("Resumed HGB fold rows differ")
                for name, expected in record["artifacts"].items():
                    if digest(folder / name) != expected:
                        raise ValueError("Resumed HGB fold artifact differs")
                probability[val] = saved.ct_probability.to_numpy()
            else:
                start = time.monotonic()
                model = HistGradientBoostingClassifier(**candidate_parameters(candidate))
                # Native binning learns from fit rows only; no scaler, imputer or random row validation.
                model.fit(fitting[features], fitting.ct_win, sample_weight=round_weights(fitting))
                probability[val] = model.predict_proba(validating[features])[:, list(model.classes_).index(1)]
                joblib.dump(model, folder / "model.joblib", compress=3)
                prediction_rows(validating, probability[val], val).to_parquet(checkpoint, index=False)
                record = {"fold": fold, "train_demos": sorted(fit_names), "validation_demos": sorted(val_names),
                    "parameters": candidate_parameters(candidate), "elapsed_seconds": time.monotonic() - start,
                    "fit_rows": len(fitting), "native_binner_fit_train_only": True, "scaler_used": False,
                    "iterations": int(model.n_iter_), "internal_validation_used": bool(model.do_early_stopping_),
                    **evaluate(validating.ct_win, probability[val], round_weights(validating)),
                    "artifacts": {name: digest(folder / name) for name in ["model.joblib", "validation_predictions.parquet"]}}
                write_json(history_path, record)
            folds.append(record)
        if not np.isfinite(probability).all():
            raise ValueError("Incomplete HGB OOF predictions")
        result = {"parameters": candidate_parameters(candidate), "plan_order": order,
            **evaluate(train.ct_win, probability, round_weights(train)), "folds": folds}
        results[candidate["id"]], oofs[candidate["id"]] = result, probability
        prediction_rows(train, probability).to_parquet(directory / "validation_predictions.parquet", index=False)
        write_json(directory / "validation_metrics.json", result)
        print(f"HGB {candidate['id']}: pooled OOF accuracy={result['accuracy']:.6f}, weighted Brier={result['round_weighted_brier']:.6f}", flush=True)
    order = [item["id"] for item in plan["candidates"]]
    chosen = select_candidate(results, order)
    candidate = next(item for item in plan["candidates"] if item["id"] == chosen)
    selection = {"schema_version": 1, "experiment": "hgb", "plan_sha256": plan_sha, **context.hashes,
        "selected_candidate": chosen, "selected_parameters": candidate_parameters(candidate),
        "validation": results[chosen], "validation_candidates": results, "threshold": .5,
        "test_used_for_selection": False, "monitoring_used_for_selection": False}
    write_json(out / "selection.json", selection)
    model = HistGradientBoostingClassifier(**candidate_parameters(candidate))
    model.fit(train[features], train.ct_win, sample_weight=round_weights(train))
    joblib.dump({"model": model, "features": features, "name": "С позициями", "algorithm": ALGORITHM,
        "feature_source": "snapshot", "feature_set": "tactical", "experiment": "hgb", "tuning": True,
        "plan_sha256": plan_sha, **context.hashes, "selected_candidate": chosen,
        "selected_parameters": candidate_parameters(candidate)}, out / "position_model.joblib", compress=3)
    prediction_rows(train, oofs[chosen]).to_parquet(out / "validation_predictions.parquet", index=False)
    context.assert_frozen()
    if digest(PLAN) != plan_sha:
        raise ValueError("HGB plan changed before final freeze")
    complete = {"schema_version": 1, "experiment": "hgb", "feature_set": "tactical", "tuning": True,
        "plan_sha256": plan_sha, **context.hashes, **context.counts, "features": features,
        "selected_candidate": chosen, "selected_parameters": candidate_parameters(candidate), "algorithm": ALGORITHM,
        "training": {"folds": 5, "candidate_count": 18, "cv_fits": 90, "final_fits": 1, "model_count": 91,
            "elapsed_seconds": time.monotonic() - started, "test_used_for_selection": False,
            "monitoring_inference_performed": False, "native_binner_fit_train_only": True, "scaler_used": False},
        "monitoring_inference_performed": False, "artifacts": {name: digest(out / name) for name in
            ["position_model.joblib", "protocol.json", "selection.json", "validation_predictions.parquet"]}}
    write_json(out / "training_complete.json", complete)
    print({"selected_candidate": chosen, "selected_parameters": candidate_parameters(candidate),
        "oof_accuracy": results[chosen]["accuracy"], "training": complete["training"]}, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
