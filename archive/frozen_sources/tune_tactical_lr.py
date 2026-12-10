"""Train-only accuracy tuning of frozen logistic-regression candidates."""

import argparse
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from tuning_common import (DEFAULT_PLAN, candidate_parameters, evaluate, finish_training, freeze_protocol,
    load_context, prediction_rows, read_json, round_weights, save_selection, write_json)

ALGORITHM = "Логистическая регрессия"


def make_model(candidate):
    return Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(**candidate_parameters(candidate), random_state=42))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    args = parser.parse_args()
    context = load_context(args.plan)
    out, _ = freeze_protocol(context, "classic", runtime={"sklearn": sklearn.__version__, "numpy": np.__version__})
    train, features, splits = context.train, context.features, context.splits()
    started = time.monotonic()
    results, all_oof = {}, {}
    for order, candidate in enumerate(context.candidates("classic")):
        candidate_dir = out / "candidates" / candidate["id"]
        candidate_dir.mkdir(parents=True, exist_ok=True)
        oof, folds = np.full(len(train), np.nan), []
        for fold, (fit, val) in enumerate(splits, 1):
            folder = candidate_dir / f"fold_{fold}"
            folder.mkdir(exist_ok=True)
            history_path, checkpoint = folder / "history.json", folder / "validation_predictions.parquet"
            fitting, validating = train.iloc[fit], train.iloc[val]
            fit_names, val_names = set(fitting.demo_filename), set(validating.demo_filename)
            assert fit_names.isdisjoint(val_names)
            if history_path.exists() and checkpoint.exists() and (folder / "state_scaler.npz").exists():
                saved = pd.read_parquet(checkpoint)
                if saved.row_index.tolist() != val.tolist():
                    raise ValueError("Resumed LR validation rows changed")
                record = read_json(history_path)
                oof[val] = saved.ct_probability.to_numpy()
            else:
                start = time.monotonic()
                model = make_model(candidate)
                model.fit(fitting[features], fitting.ct_win, classifier__sample_weight=round_weights(fitting))
                oof[val] = model.predict_proba(validating[features])[:, list(model.classes_).index(1)]
                np.savez(folder / "state_scaler.npz", mean=model.named_steps["scaler"].mean_,
                    scale=model.named_steps["scaler"].scale_, imputer=model.named_steps["imputer"].statistics_)
                record = {"fold": fold, "train_demos": sorted(fit_names), "validation_demos": sorted(val_names),
                    "elapsed_seconds": time.monotonic() - start, "iterations": model.named_steps["classifier"].n_iter_.tolist(),
                    **evaluate(validating.ct_win, oof[val], round_weights(validating))}
                prediction_rows(validating, oof[val], val).to_parquet(checkpoint, index=False)
                write_json(history_path, record)
            folds.append(record)
        if not np.isfinite(oof).all():
            raise ValueError("Incomplete LR OOF predictions")
        result = {"parameters": candidate_parameters(candidate), "plan_order": order,
            **evaluate(train.ct_win, oof, round_weights(train)), "folds": folds}
        results[candidate["id"]], all_oof[candidate["id"]] = result, oof
        prediction_rows(train, oof).to_parquet(candidate_dir / "validation_predictions.parquet", index=False)
        write_json(candidate_dir / "validation_metrics.json", result)
        print(f"LR {candidate['id']}: pooled OOF accuracy={result['accuracy']:.6f}, weighted Brier={result['round_weighted_brier']:.6f}", flush=True)
    selection = save_selection(context, "classic", results)
    selected = next(item for item in context.candidates("classic") if item["id"] == selection["selected_candidate"])
    model = make_model(selected)
    model.fit(train[features], train.ct_win, classifier__sample_weight=round_weights(train))
    # No monitoring probabilities or test metadata are written into the frozen estimator.
    joblib.dump({"model": model, "features": features, "feature_source": "snapshot", "feature_set": "tactical",
        "experiment": "tuned", "plan_sha256": context.plan_sha256, **context.hashes,
        "selected_candidate": selection["selected_candidate"], "selected_parameters": selection["selected_parameters"],
        "name": "С позициями", "algorithm": ALGORITHM}, out / "position_model.joblib")
    prediction_rows(train, all_oof[selection["selected_candidate"]]).to_parquet(out / "validation_predictions.parquet", index=False)
    complete = finish_training(context, "classic", selection, ALGORITHM,
        {"elapsed_seconds": time.monotonic() - started, "folds": 5, "candidate_count": len(results),
         "model_count": len(results) * 5 + 1, "test_used_for_selection": False,
         "monitoring_inference_performed": False, "final_epochs": None})
    print({"selected_candidate": selection["selected_candidate"], "parameters": selection["selected_parameters"],
           "oof_accuracy": selection["validation"]["accuracy"], "training": complete["training"]}, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
