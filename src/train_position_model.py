"""Group-validated models for round-state prediction. Use --output-dir for a safe trial."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, classification_report, confusion_matrix, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from position_features import BASE_FEATURES, POSITION_FEATURES
from project_paths import ROOT, project_file

DEFAULT_DATASET = ROOT / "data" / "position_dataset_50"
DEFAULT_OUTPUT = project_file(ROOT, "position_model_metrics.json").parent


def split_stage_states(states):
    """Reserve fresh demos without exposing them to fitting or monitoring inference."""
    if not states.split.isin(["train", "test", "holdout"]).all():
        raise ValueError("Only train/test/holdout roles are supported")
    for key in ("demo_filename", "demo_sha256"):
        if states[key].isna().any() or not states.groupby(key).split.nunique().eq(1).all():
            raise ValueError(f"A demo has missing identity or multiple split roles: {key}")
    if states.duplicated(["demo_sha256", "tick"]).any():
        raise ValueError("Duplicate demo snapshots")
    if "cohort" in states:
        if not states.loc[states.cohort.eq("new_holdout"), "split"].eq("test").all():
            raise ValueError("Legacy monitoring demos cannot enter training")
        if not states.loc[states.cohort.eq("fresh_holdout_70"), "split"].eq("holdout").all():
            raise ValueError("Fresh holdout demos cannot enter training/monitoring")
        if not states.loc[states.cohort.isin(["expansion_train", "expansion_50_train", "expansion_70_train"]), "split"].eq("train").all():
            raise ValueError("Expansion training demos have the wrong role")
    train = states[states.split.eq("train")].copy().reset_index(drop=True)
    test = states[states.split.eq("test")].copy().reset_index(drop=True)
    if not set(pd.concat([train.ct_win, test.ct_win]).unique()) <= {0, 1}:
        raise ValueError("Active train/test target must be binary")
    reserved = states[states.split.eq("holdout")]
    if train.demo_sha256.nunique() < 2 or test.empty:
        raise ValueError("Need at least two training demos and monitoring test data")
    reservation = {"demos": int(reserved.demo_sha256.nunique()), "states": len(reserved),
        "rounds": len(reserved[["demo_sha256", "round"]].drop_duplicates()),
        "demo_sha256": sorted(reserved.demo_sha256.unique()),
        "demo_filenames": sorted(reserved.demo_filename.unique()),
        "used_for_training": False, "used_for_selection": False, "inference_performed": False}
    return train, test, reservation


def feature_sets(feature_set="original"):
    """Keep the old 9/34 predictors available beside equipment-enriched inputs."""
    if feature_set == "original":
        return list(BASE_FEATURES), list(BASE_FEATURES + POSITION_FEATURES)
    if feature_set == "equipment":
        from equipment_features import ENRICHED_BASE_FEATURES, ENRICHED_POSITION_FEATURES
        return list(ENRICHED_BASE_FEATURES), list(ENRICHED_POSITION_FEATURES)
    if feature_set == "tactical":
        from equipment_features import ENRICHED_BASE_FEATURES
        from tactical_features import TACTICAL_FEATURES
        return list(ENRICHED_BASE_FEATURES), list(TACTICAL_FEATURES)
    raise ValueError(f"Unknown feature set: {feature_set}")


def snapshot_keys_sha256(frame):
    """Comparable identity/target fingerprint even when predictors are added."""
    keys = frame[["demo_sha256", "round", "tick", "ct_win"]].sort_values(
        ["demo_sha256", "tick"]).reset_index(drop=True)
    return hashlib.sha256(pd.util.hash_pandas_object(keys, index=False).to_numpy().tobytes()).hexdigest()


def model_candidates():
    """Одинаковые кандидаты для экспериментов с позициями и без них."""
    def imputer():
        return SimpleImputer(strategy="median", keep_empty_features=True)
    return {
        "Логистическая регрессия": Pipeline([
            ("imputer", imputer()), ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=1.0, max_iter=2000, random_state=42)),
        ]),
        "Случайный лес": Pipeline([
            ("imputer", imputer()),
            ("classifier", RandomForestClassifier(n_estimators=200, min_samples_leaf=10,
                max_features=0.8, random_state=42, n_jobs=4)),
        ]),
        "Градиентный бустинг": Pipeline([
            ("imputer", imputer()),
            # Случайный внутренний validation смешал бы кадры одной демки.
            ("classifier", HistGradientBoostingClassifier(learning_rate=0.05,
                max_iter=150, max_leaf_nodes=15, min_samples_leaf=20,
                l2_regularization=5.0, early_stopping=False, random_state=42)),
        ]),
    }


def round_weights(frame, demo_column="demo_filename", round_column="round"):
    """Суммарный вес каждого раунда одинаков независимо от его длины."""
    counts = frame.groupby([demo_column, round_column])[round_column].transform("size")
    weights = 1.0 / counts.to_numpy(dtype=float)
    return weights / weights.mean()


def fit_weighted(model, X, y, weights):
    model.fit(X, y, classifier__sample_weight=weights)
    return model


def evaluate(y, probability, weights):
    y, probability = np.asarray(y), np.asarray(probability)
    predicted = (probability >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "brier": float(brier_score_loss(y, probability)),
        "round_weighted_accuracy": float(accuracy_score(y, predicted, sample_weight=weights)),
        "round_weighted_brier": float(brier_score_loss(y, probability, sample_weight=weights)),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else None,
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        "class_order": ["T", "CT"],
        "classification_report": classification_report(y, predicted, labels=[0, 1],
            target_names=["T", "CT"], zero_division=0, output_dict=True),
        "states": len(y),
    }


def cohort_metrics(test, probability):
    """Новые отложенные матчи и уже просмотренный пилот считаются отдельно."""
    result = {}
    for cohort, subset in test.groupby("cohort", sort=True):
        positions = subset.index.to_numpy()
        p = np.asarray(probability)[positions]
        first = subset.sort_values("tick").drop_duplicates(["demo_filename", "round"])
        first_p = np.asarray(probability)[first.index.to_numpy()]
        result[cohort] = {
            **evaluate(subset.ct_win, p, round_weights(subset)),
            "demos": int(subset.demo_filename.nunique()),
            "rounds": len(subset[["demo_filename", "round"]].drop_duplicates()),
            "round_start_accuracy": float(accuracy_score(first.ct_win, first_p >= 0.5)),
            "round_start_brier": float(brier_score_loss(first.ct_win, first_p)),
        }
    return result


def grouped_cv(X, y, metadata, folds=5, demo_column="demo_filename", round_column="round"):
    """Общие разбиения по целым демкам. Тест сюда не передаётся."""
    groups = metadata[demo_column].to_numpy()
    n_splits = min(folds, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError("Need at least two training demos")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    splits = list(splitter.split(X, y, groups))
    weights = round_weights(metadata, demo_column, round_column)
    results = {}
    for name, candidate in model_candidates().items():
        oof = np.full(len(X), np.nan)
        details = []
        for fold, (fit, val) in enumerate(splits, start=1):
            assert set(groups[fit]).isdisjoint(groups[val]), "Demo leakage across folds"
            local_weights = round_weights(metadata.iloc[fit], demo_column, round_column)
            trial = fit_weighted(clone(candidate), X.iloc[fit], y.iloc[fit], local_weights)
            oof[val] = trial.predict_proba(X.iloc[val])[:, 1]
            details.append({"fold": fold, "train_demos": sorted(set(groups[fit])),
                "validation_demos": sorted(set(groups[val])),
                "round_weighted_brier": float(brier_score_loss(y.iloc[val], oof[val], sample_weight=weights[val]))})
        if not np.isfinite(oof).all():
            raise ValueError("Missing out-of-fold predictions")
        results[name] = {"round_weighted_brier": float(brier_score_loss(y, oof, sample_weight=weights)),
            "brier": float(brier_score_loss(y, oof)), "accuracy": float(accuracy_score(y, oof >= 0.5)),
            "folds": details}
        print(f"CV {name}: round-weighted Brier={results[name]['round_weighted_brier']:.4f}", flush=True)
    selected = min(results, key=lambda name: results[name]["round_weighted_brier"])
    return selected, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--feature-set", choices=["original", "equipment"], default="original")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()
    stage_dir = args.dataset_dir.resolve()
    dataset_dir = stage_dir
    if args.feature_set == "equipment":
        dataset_dir /= "equipment"
    args.data = args.data or dataset_dir / "position_states.parquet"
    args.output_dir = args.output_dir or (dataset_dir / "classic" if args.feature_set == "equipment" or stage_dir != DEFAULT_DATASET else DEFAULT_OUTPUT)
    if args.feature_set == "equipment" and args.output_dir.resolve() in {ROOT, DEFAULT_OUTPUT}:
        parser.error("Use a separate output directory for the equipment experiment")
    if stage_dir != DEFAULT_DATASET and not args.output_dir.resolve().is_relative_to(stage_dir):
        parser.error("New stage outputs must stay inside its own dataset directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if stage_dir != DEFAULT_DATASET and (args.output_dir / "position_model_metrics.json").exists():
        raise ValueError("Completed stage exists; preserve its models and metrics")
    with args.data.open("rb") as source:
        dataset_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    data_file = args.data.resolve().relative_to(ROOT).as_posix() if args.data.resolve().is_relative_to(ROOT) else str(args.data.resolve())
    df = pd.read_parquet(args.data)
    base_features, position_features = feature_sets(args.feature_set)
    if "cohort" not in df:
        df["cohort"] = "legacy_pilot"
    if not df.loc[df.cohort == "new_holdout", "split"].eq("test").all():
        raise ValueError("New holdout demos cannot be used for training")
    if not df.loc[df.cohort.isin(["expansion_train", "expansion_50_train"]), "split"].eq("train").all():
        raise ValueError("Expansion training demos have the wrong split")
    train, test, reserved = split_stage_states(df)
    if train.demo_filename.nunique() < 2 or test.demo_filename.nunique() < 1:
        raise SystemExit("Need at least 2 train demos and 1 test demo")
    assert set(train.demo_filename).isdisjoint(test.demo_filename)
    if "demo_sha256" in df:
        assert df.demo_sha256.notna().all(), "Missing demo SHA-256"
        assert set(train.demo_sha256).isdisjoint(test.demo_sha256), "Same demo hash in train and test"
        assert not df.duplicated(["demo_sha256", "tick"]).any(), "Duplicate demo-hash snapshots"
    assert not df.duplicated(["demo_filename", "tick"]).any(), "Duplicate snapshots"
    assert set(df.ct_win.unique()) <= {0, 1}, "Unknown target label"
    active = pd.concat([train, test], ignore_index=True)
    if not np.isfinite(active[position_features].to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite features")
    if stage_dir != DEFAULT_DATASET or reserved["demos"]:
        protocol = {"schema_version": 1, "dataset_sha256": dataset_sha256, "data_file": data_file,
            "feature_set": args.feature_set, "features": {"Без позиций": base_features, "С позициями": position_features},
            "folds": args.folds, "splitter": "StratifiedGroupKFold(shuffle=True, random_state=42)",
            "candidates": {name: model.named_steps["classifier"].get_params(deep=False) for name, model in model_candidates().items()},
            "selection": "minimum pooled OOF round-weighted Brier; train demos only",
            "training_weights": "equal total weight per round", "imputer": "median", "LR_scaler": "StandardScaler",
            "train_demo_sha256": sorted(train.demo_sha256.unique()), "test_demo_sha256": sorted(test.demo_sha256.unique()),
            "reserved_holdout": reserved, "test_snapshot_keys_sha256": snapshot_keys_sha256(test)}
        protocol_path = args.output_dir / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Frozen classic protocol differs; preserve this experiment")
        protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    metrics, prediction_rows = {}, []
    test_weights = round_weights(test)
    first = test.sort_values("tick").drop_duplicates(["demo_filename", "round"])
    for name, features in (("Без позиций", base_features), ("С позициями", position_features)):
        print(f"\n{name}: {len(features)} features", flush=True)
        selected, validation = grouped_cv(train[features], train.ct_win, train, args.folds)
        # Выбор уже зафиксирован. Метрики остальных кандидатов нужны для отчёта.
        candidate_tests, fitted = {}, {}
        for label, candidate in model_candidates().items():
            fitted[label] = fit_weighted(candidate, train[features], train.ct_win, round_weights(train))
            p = fitted[label].predict_proba(test[features])[:, 1]
            candidate_tests[label] = evaluate(test.ct_win, p, test_weights)
            candidate_tests[label]["test_cohorts"] = cohort_metrics(test, p)
        model = fitted[selected]
        probability = model.predict_proba(test[features])[:, 1]
        result = {"algorithm": selected, "selection_metric": "out_of_fold_round_weighted_brier",
            "validation_brier": {label: row["round_weighted_brier"] for label, row in validation.items()},
            "validation": validation, **candidate_tests[selected], "candidate_test_metrics": candidate_tests}
        first_p = model.predict_proba(first[features])[:, 1]
        result["round_start_accuracy"] = float(accuracy_score(first.ct_win, first_p >= 0.5))
        result["round_start_brier"] = float(brier_score_loss(first.ct_win, first_p))
        result["per_demo"] = {}
        for demo, subset in test.groupby("demo_filename", sort=True):
            p = probability[subset.index.to_numpy()]
            result["per_demo"][demo] = evaluate(subset.ct_win, p, round_weights(subset))
        metrics[name] = result
        filename = "position_model.joblib" if name == "С позициями" else "position_baseline_model.joblib"
        joblib.dump({"model": model, "features": features, "feature_source": "snapshot",
            "feature_set": args.feature_set,
            "dataset_sha256": dataset_sha256, "data_file": data_file,
            "metrics": {"algorithm": selected, "test_accuracy": result["accuracy"], "test_brier": result["brier"],
                "train_matches": int(train.demo_filename.nunique()),
                "test_matches": int(test.demo_filename.nunique())}, "name": name}, args.output_dir / filename)
        metadata = [column for column in ("demo_filename", "demo_sha256", "split", "cohort", "round", "tick", "ct_win") if column in test]
        predictions = test[metadata].copy()
        predictions["variant"], predictions["algorithm"], predictions["ct_probability"] = name, selected, probability
        prediction_rows.append(predictions)
        print(f"Selected {selected}: test accuracy={result['accuracy']:.3f}, Brier={result['brier']:.3f}", flush=True)
    cohort_counts = {}
    for (split, cohort), subset in df.groupby(["split", "cohort"], sort=True):
        cohort_counts[f"{split}/{cohort}"] = {"demos": int(subset.demo_filename.nunique()),
            "states": len(subset), "rounds": len(subset[["demo_filename", "round"]].drop_duplicates())}
    source_states = stage_dir / "position_states.parquet"
    report = {"dataset_sha256": dataset_sha256, "data_file": data_file, "cohorts": cohort_counts,
        "feature_set": args.feature_set,
        "features": {"Без позиций": base_features, "С позициями": position_features},
        "source_state_dataset_sha256": hashlib.sha256(source_states.read_bytes()).hexdigest(),
        "snapshot_keys_sha256": snapshot_keys_sha256(df),
        "test_snapshot_keys_sha256": snapshot_keys_sha256(test),
        "train_demos": int(train.demo_filename.nunique()), "test_demos": int(test.demo_filename.nunique()),
        "train_states": len(train), "test_states": len(test),
        "train_rounds": len(train[["demo_filename", "round"]].drop_duplicates()),
        "test_rounds": len(test[["demo_filename", "round"]].drop_duplicates()),
        "evaluation": {"split_unit": "whole demo", "training_weights": "equal total weight per round",
            "selection": "minimum round-weighted out-of-fold Brier on train demos only",
            "test_note": "The same 9 test demos are retained across the 32- and 50-demo runs. The 6-demo new_holdout cohort was fixed before collection and is now a reused monitoring benchmark, not a fresh unseen final test."},
        "models": metrics}
    if stage_dir != DEFAULT_DATASET or reserved["demos"]:
        report["schema_version"] = 1
        report["reserved_holdout"] = reserved
        report["dataset_dir"] = stage_dir.relative_to(ROOT).as_posix()
        report.update(dataset_demos=int(df.demo_sha256.nunique()), dataset_states=len(df),
                      holdout_demos=reserved["demos"], holdout_states=reserved["states"])
    (args.output_dir / "position_model_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pd.concat(prediction_rows, ignore_index=True).to_csv(args.output_dir / "position_predictions.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
