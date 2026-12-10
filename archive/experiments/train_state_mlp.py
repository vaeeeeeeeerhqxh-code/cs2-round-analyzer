"""Compare two fixed MLPs using whole-demo CV, then evaluate once on the frozen test."""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold

from equipment_features import ENRICHED_POSITION_FEATURES
from state_mlp import predict_scaled, prediction_function
from train_position_model import cohort_metrics, evaluate, round_weights, snapshot_keys_sha256, split_stage_states, feature_sets

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "data/position_dataset_50"
DATA = ROOT / "data/position_dataset_50/equipment"
FEATURES = list(ENRICHED_POSITION_FEATURES)
CANDIDATES = {"MLP-32": [32], "MLP-64-32": [64, 32]}
DIRECTORIES = {"MLP-32": "candidate_mlp_32", "MLP-64-32": "candidate_mlp_64_32"}
SETTINGS = {"optimizer": "Adam", "learning_rate": .001, "batch_size": 128,
            "max_epochs": 35, "patience": 5, "min_delta": .0001, "seed": 42,
            "folds": 5, "dropout": .1, "hidden_l2": .0001,
            "loss": "mean(round_weight * binary_crossentropy) + sum(hidden kernel L2)",
            "weights": "equal total weight per round, mean one over each fit partition",
            "selection_metric": "pooled OOF round-weighted Brier",
            "final_epochs": "integer median of selected candidate fold best epochs"}
METADATA = ["demo_filename", "demo_sha256", "split", "cohort", "round", "tick", "ct_win"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def fit_scaler(frame, path, features=None):
    """Unweighted population mean/std, fitted only to this fold's training rows."""
    features = FEATURES if features is None else features
    values = frame[features].to_numpy(dtype=np.float32)
    mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = values.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.
    np.savez(path, mean=mean, scale=scale)
    return mean, scale


def make_model(candidate, tf, seed, features=None):
    tf.keras.utils.set_random_seed(seed)
    features = FEATURES if features is None else features
    layers = [tf.keras.layers.Input((len(features),), name="state")]
    for i, width in enumerate(CANDIDATES[candidate]):
        layers.append(tf.keras.layers.Dense(width, activation="relu",
                      kernel_regularizer=tf.keras.regularizers.L2(SETTINGS["hidden_l2"]), name=f"hidden_{i + 1}"))
        # Both predefined candidates use one dropout after their first hidden layer.
        if i == 0:
            layers.append(tf.keras.layers.Dropout(SETTINGS["dropout"], name="state_dropout"))
    layers.append(tf.keras.layers.Dense(1, activation="sigmoid", name="ct_probability"))
    return tf.keras.Sequential(layers, name=DIRECTORIES[candidate])


def train_function(model, tf):
    optimizer = tf.keras.optimizers.Adam(learning_rate=SETTINGS["learning_rate"])
    optimizer.build(model.trainable_variables)

    @tf.function(input_signature=[tf.TensorSpec((None, int(model.input_shape[-1])), tf.float32),
                                 tf.TensorSpec((None,), tf.float32), tf.TensorSpec((None,), tf.float32)])
    def step(x, y, weights):
        with tf.GradientTape() as tape:
            probability = model(x, training=True)
            losses = tf.keras.losses.binary_crossentropy(y[:, None], probability)
            loss = tf.reduce_mean(losses * weights) + tf.add_n(model.losses)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss
    return step


def epoch_fit(x, y, weights, step, epoch, seed):
    order = np.random.default_rng(seed + epoch).permutation(len(x))
    total = 0.
    for start in range(0, len(x), SETTINGS["batch_size"]):
        rows = order[start:start + SETTINGS["batch_size"]]
        loss = float(step(x[rows], y[rows], weights[rows]).numpy())
        if not np.isfinite(loss):
            raise ValueError("Non-finite training loss")
        total += loss * len(rows)
    return total / len(x)


def fit_fold(model, x_fit, y_fit, fit_w, x_val, y_val, val_w, tf, seed, label):
    step = train_function(model, tf)
    predict = prediction_function(model, tf, int(model.input_shape[-1]))
    best_score, best_epoch, best_weights, stale = float("inf"), 0, None, 0
    history, started = [], time.monotonic()
    for epoch in range(1, SETTINGS["max_epochs"] + 1):
        loss = epoch_fit(x_fit, y_fit, fit_w, step, epoch, seed)
        p = predict_scaled(x_val, predict)
        score = float(brier_score_loss(y_val, p, sample_weight=val_w))
        history.append({"epoch": epoch, "weighted_training_loss_with_l2": loss,
                        "validation_round_weighted_brier": score})
        if score < best_score - SETTINGS["min_delta"]:
            best_score, best_epoch, best_weights, stale = score, epoch, model.get_weights(), 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or stale >= SETTINGS["patience"]:
            print(f"{label}: epoch={epoch}, loss={loss:.5f}, val Brier={score:.5f}, best epoch={best_epoch}", flush=True)
        if stale >= SETTINGS["patience"]:
            break
    model.set_weights(best_weights)
    return predict_scaled(x_val, predict), {"best_epoch": best_epoch,
        "best_round_weighted_brier": best_score, "elapsed_seconds": time.monotonic() - started,
        "epochs": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--feature-set", choices=["equipment", "tactical"], default="equipment")
    args = parser.parse_args()
    stage_dir = args.dataset_dir.resolve()
    data_dir = stage_dir / args.feature_set
    features = feature_sets(args.feature_set)[1]
    out = (args.output_dir or data_dir / "mlp").resolve()
    if not out.is_relative_to(data_dir / "mlp"):
        parser.error("MLP outputs must stay inside the separate equipment/mlp folder")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        raise ValueError("Completed experiment already exists; preserve it instead of retraining")
    data_path = data_dir / "position_states.parquet"
    states = pd.read_parquet(data_path)
    train, test, reserved = split_stage_states(states)
    if args.feature_set == "equipment" and len(features) != 74:
        raise ValueError("Expected the frozen 74-feature equipment schema")
    if (set(train.demo_sha256) & set(test.demo_sha256)
            or set(train.demo_filename) & set(test.demo_filename)
            or states.duplicated(["demo_sha256", "tick"]).any()
            or not set(states.ct_win.unique()) <= {0, 1}):
        raise ValueError("Invalid frozen split/keys/target")
    if not np.isfinite(train[features].to_numpy(dtype=np.float32)).all():
        raise ValueError("Non-finite training predictors")
    forbidden = set(METADATA)
    assert not forbidden.intersection(features) and len(set(features)) == len(features)
    data_sha = digest(data_path)
    zones_sha = None
    if args.feature_set == "tactical":
        zones_sha = digest(ROOT / "mirage_zones.json")
        if json.loads((data_dir / "feature_manifest.json").read_text(encoding="utf-8"))["zones_sha256"] != zones_sha:
            raise ValueError("Tactical dataset and semantic-zone geometry differ")
    baseline = data_dir / "classic/position_model.joblib"
    baseline_hash = digest(baseline)
    bundle = joblib.load(baseline)  # Preflight only: never refit or run test here.
    if bundle["dataset_sha256"] != data_sha or bundle["features"] != features:
        raise ValueError("Saved tabular reference uses different rows or predictors")
    del bundle
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.keras.utils.set_random_seed(SETTINGS["seed"])
    tf.config.experimental.enable_op_determinism()
    protocol = {"schema_version": 1, "dataset_sha256": data_sha,
        "source_state_dataset_sha256": digest(stage_dir / "position_states.parquet"),
        "snapshot_keys_sha256": snapshot_keys_sha256(states), "test_snapshot_keys_sha256": snapshot_keys_sha256(test),
        "features": features, "feature_set": args.feature_set, "candidates": CANDIDATES,
        "candidate_directories": DIRECTORIES, "training": SETTINGS,
        "train_demo_sha256": sorted(train.demo_sha256.unique()), "test_demo_sha256": sorted(test.demo_sha256.unique()),
        "baseline_preflight": {"artifact": baseline.relative_to(ROOT).as_posix(), "sha256": baseline_hash, "refitted": False},
        "test_policy": "Nine reused monitoring demos; one inference after CV selection/final fit; no test tuning",
        "preprocessing": "float32 inputs; population mean/std computed float64 then cast float32; std below 1e-6 becomes one; train-only fit",
        "runtime": {"tensorflow": tf.__version__, "keras": tf.keras.__version__, "numpy": np.__version__}}
    if stage_dir != DEFAULT_DATASET or reserved["demos"]:
        protocol.update(dataset_dir=stage_dir.relative_to(ROOT).as_posix(), reserved_holdout=reserved,
                        test_policy="Reused monitoring demos; reserved holdout excluded until all models are frozen")
    if args.feature_set == "tactical":
        protocol["test_policy"] = "Both 9-demo and 5-demo sets were previously viewed monitoring sets; neither enters fit/CV; five scored only after all tactical families freeze"
        protocol["reserved_holdout"]["previously_evaluated_monitoring"] = True
        protocol.update(zones_sha256=zones_sha, feature_manifest_sha256=digest(data_dir / "feature_manifest.json"),
                        source_state_dataset_sha256=digest(stage_dir / "equipment/position_states.parquet"))
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Frozen protocol differs; preserve this folder and choose a new child output folder")
    write_json(protocol_path, protocol)  # All choices fixed before neural fitting.
    started = time.monotonic()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(splitter.split(train[features], train.ct_win, train.demo_filename))
    raw = train[features].to_numpy(dtype=np.float32)
    y = train.ct_win.to_numpy(dtype=np.float32)
    candidates, predictions = {}, {}
    for candidate in CANDIDATES:
        candidate_dir = out / DIRECTORIES[candidate]
        candidate_dir.mkdir(exist_ok=True)
        oof, folds = np.full(len(train), np.nan), []
        for fold, (fit, val) in enumerate(splits, start=1):
            fold_dir = candidate_dir / f"fold_{fold}"
            fold_dir.mkdir(exist_ok=True)
            fitting, validating = train.iloc[fit], train.iloc[val]
            fit_names, val_names = set(fitting.demo_filename), set(validating.demo_filename)
            assert fit_names.isdisjoint(val_names) and (fit_names | val_names).isdisjoint(set(test.demo_filename))
            checkpoint, history_path = fold_dir / "validation_predictions.parquet", fold_dir / "history.json"
            if checkpoint.exists() and history_path.exists() and (fold_dir / "state_scaler.npz").exists():
                saved = pd.read_parquet(checkpoint)
                if saved.row_index.tolist() != val.tolist():
                    raise ValueError("Saved fold has different rows")
                result = json.loads(history_path.read_text(encoding="utf-8"))
                oof[val] = saved.ct_probability.to_numpy()
                print(f"Resume {candidate} fold {fold}", flush=True)
            else:
                tf.keras.backend.clear_session()
                gc.collect()
                mean, scale = fit_scaler(fitting, fold_dir / "state_scaler.npz", features)
                model = make_model(candidate, tf, SETTINGS["seed"] + fold, features)
                p, result = fit_fold(model, (raw[fit] - mean) / scale, y[fit], round_weights(fitting).astype(np.float32),
                    (raw[val] - mean) / scale, y[val], round_weights(validating), tf,
                    SETTINGS["seed"] + fold, f"{candidate} fold {fold}/5")
                oof[val] = p
                saved = validating[METADATA].copy()
                saved["row_index"], saved["ct_probability"] = val, p
                saved.to_parquet(checkpoint, index=False)
                write_json(history_path, result)
                del model
            folds.append({"fold": fold, "train_demos": sorted(fit_names), "validation_demos": sorted(val_names), **result})
        if not np.isfinite(oof).all():
            raise ValueError("Incomplete out-of-fold predictions")
        score = evaluate(y, oof, round_weights(train))
        candidates[candidate] = {**score, "folds": folds}
        predictions[candidate] = oof
        saved = train[METADATA].copy()
        saved["row_index"], saved["ct_probability"] = np.arange(len(train)), oof
        saved.to_parquet(candidate_dir / "validation_predictions.parquet", index=False)
        write_json(candidate_dir / "validation_metrics.json", candidates[candidate])
        print(f"{candidate}: pooled OOF round-weighted Brier={score['round_weighted_brier']:.6f}", flush=True)
    selected = min(candidates, key=lambda name: candidates[name]["round_weighted_brier"])
    epochs = [fold["best_epoch"] for fold in candidates[selected]["folds"]]
    final_epochs = max(1, int(np.median(epochs)))
    selection = {"selected_candidate": selected, "fold_best_epochs": epochs, "final_epochs": final_epochs,
        "test_used_for_selection": False, "selection_metric": SETTINGS["selection_metric"],
        "validation_candidates": candidates}
    write_json(out / "validation_selection.json", selection)
    tf.keras.backend.clear_session()
    gc.collect()
    mean, scale = fit_scaler(train, out / "state_scaler.npz", features)
    write_json(out / "feature_schema.json", {"schema_version": 1, "feature_set": args.feature_set, "features": features,
        "state_width": len(features), "target": "ct_win", "output": "P(CT wins)", "selected_candidate": selected})
    model = make_model(selected, tf, SETTINGS["seed"], features)
    step, x, weights = train_function(model, tf), (raw - mean) / scale, round_weights(train).astype(np.float32)
    final_history = []
    print(f"Selected {selected}; final fit on {train.demo_sha256.nunique()} demos for {final_epochs} epochs", flush=True)
    for epoch in range(1, final_epochs + 1):
        loss = epoch_fit(x, y, weights, step, epoch, SETTINGS["seed"])
        final_history.append({"epoch": epoch, "weighted_training_loss_with_l2": loss})
        print(f"Final epoch {epoch}/{final_epochs}: loss={loss:.5f}", flush=True)
    model.save(out / "model.keras")
    # Selection and final epoch count are now immutable. This is the sole test inference.
    test_values = test[features].to_numpy(dtype=np.float32)
    if not np.isfinite(test_values).all():
        raise ValueError("Non-finite test predictors")
    p = predict_scaled((test_values - mean) / scale, prediction_function(model, tf, len(features)))
    result = {"algorithm": selected, **evaluate(test.ct_win, p, round_weights(test)),
        "selection_metric": SETTINGS["selection_metric"], "validation": candidates[selected],
        "test_cohorts": cohort_metrics(test, p), "per_demo": {}}
    for name, subset in test.groupby("demo_filename", sort=True):
        result["per_demo"][name] = evaluate(subset.ct_win, p[subset.index], round_weights(subset))
    first = test.sort_values("tick").drop_duplicates(["demo_sha256", "round"])
    result["round_start_accuracy"] = float(np.mean((p[first.index] >= .5) == first.ct_win.to_numpy()))
    result["round_start_brier"] = float(brier_score_loss(first.ct_win, p[first.index]))
    result["phases"] = {label: evaluate(test.loc[mask, "ct_win"], p[mask], round_weights(test.loc[mask]))
        for label, mask in [("5v5", test.ct_alive.eq(5) & test.t_alive.eq(5)),
                            ("preplant", test.bomb_planted.eq(0)), ("postplant", test.bomb_planted.eq(1))] if mask.any()}
    saved = test[METADATA].copy()
    saved["row_index"], saved["ct_probability"], saved["variant"], saved["algorithm"] = np.arange(len(test)), p, "С позициями", selected
    saved.to_parquet(out / "test_predictions.parquet", index=False)
    saved = train[METADATA].copy()
    saved["row_index"], saved["ct_probability"] = np.arange(len(train)), predictions[selected]
    saved.to_parquet(out / "validation_predictions.parquet", index=False)
    if digest(baseline) != baseline_hash:
        raise ValueError("Saved tabular baseline changed during training")
    report = {"schema_version": 1, "data_file": data_path.relative_to(ROOT).as_posix(), "dataset_sha256": data_sha,
        "source_state_dataset_sha256": protocol["source_state_dataset_sha256"],
        "snapshot_keys_sha256": protocol["snapshot_keys_sha256"], "test_snapshot_keys_sha256": protocol["test_snapshot_keys_sha256"],
        "feature_set": args.feature_set, "state_features": features, "features": {"С позициями": features},
        "selected_candidate": selected, "algorithm": selected,
        "train_demos": int(train.demo_sha256.nunique()), "test_demos": int(test.demo_sha256.nunique()), "train_states": len(train), "test_states": len(test),
        "train_rounds": len(train[["demo_sha256", "round"]].drop_duplicates()),
        "test_rounds": len(test[["demo_sha256", "round"]].drop_duplicates()),
        "models": {"С позициями": result}, "validation_candidates": candidates,
        "training": {"final_epochs": final_epochs, "parameters": model.count_params(),
            "elapsed_seconds": time.monotonic() - started, "folds": 5, "candidate_count": 2,
            "model_count": 11, "test_used_for_selection": False, "test_inference_passes": 1},
        "evaluation": {"unit": "same 3948 five-second anchors; whole-demo split",
            "selection": "two predefined MLP candidates, grouped train-only OOF Brier; median best CV epoch for final fit",
            "limitation": "Nine reused monitoring demos, not a fresh final holdout; added model may perform worse"}}
    if stage_dir != DEFAULT_DATASET or reserved["demos"]:
        report.update(dataset_dir=stage_dir.relative_to(ROOT).as_posix(), reserved_holdout=reserved)
        report.update(dataset_demos=int(states.demo_sha256.nunique()), dataset_states=len(states),
                      holdout_demos=reserved["demos"], holdout_states=reserved["states"])
        report["evaluation"]["unit"] = f"same {len(test)} monitoring anchors; whole-demo split; holdout reserved"
    if args.feature_set == "tactical":
        report["evaluation"]["limitation"] = "Both nine-demo and five-demo evaluation sets are reused monitoring sets, not fresh holdouts"
        report.update(zones_sha256=zones_sha, feature_manifest_sha256=protocol["feature_manifest_sha256"], holdout_reused=True)
    write_json(out / "training_history.json", {"candidates": {name: row["folds"] for name, row in candidates.items()}, "final": final_history})
    write_json(out / "metrics.json", report)
    print(json.dumps({"algorithm": selected, "accuracy": result["accuracy"], "brier": result["brier"],
        "round_weighted_brier": result["round_weighted_brier"], "training": report["training"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
