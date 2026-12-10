"""Train a small event-history GRU on fixed, whole-demo groups.

The original tabular models and their histories are never overwritten.
"""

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

from event_gru_predictor import input_signature, predict_encoded, prediction_function, state_input_width
from event_tokenizer import EventTokenizer, STATE_FEATURES, batches
from train_position_model import cohort_metrics, evaluate, round_weights, feature_sets, snapshot_keys_sha256, split_stage_states

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "data" / "position_dataset_50"
VARIANT = "События + позиции"
ALGORITHM = "GRU + события и позиции"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def make_model(tokenizer, tf, units=32, seed=42):
    tf.keras.utils.set_random_seed(seed)
    layers = tf.keras.layers
    cardinality = {"event_type": max(tokenizer.event_types.values()) + 1,
                   "weapon": len(tokenizer.weapon), "grenade": len(tokenizer.grenade),
                   "side": 3, "actor": 11, "target": 11}
    dimensions = {"event_type": 16, "weapon": 8, "grenade": 4, "side": 4, "actor": 4, "target": 4}
    inputs, embeddings = {}, []
    for name, count in cardinality.items():
        inputs[name] = layers.Input((None,), dtype="int32", name=name)
        embeddings.append(layers.Embedding(count, dimensions[name], name=f"{name}_embedding")(inputs[name]))
    inputs["event_numbers"] = layers.Input((None, 10), name="event_numbers")
    inputs["state"] = layers.Input((len(tokenizer.state_features) + 2,), name="state")
    event_vectors = layers.Concatenate(name="event_fields")([*embeddings, inputs["event_numbers"]])
    event_vectors = layers.Dense(32, activation="tanh", name="event_projection")(event_vectors)
    mask = tf.keras.ops.not_equal(inputs["event_type"], 0)
    memory = layers.GRU(units, name="event_memory")(event_vectors, mask=mask)
    memory = layers.Dropout(.1, name="memory_dropout")(memory)
    snapshot = layers.Dense(32, activation="relu", name="position_state")(inputs["state"])
    combined = layers.Concatenate(name="history_and_state")([memory, snapshot])
    combined = layers.Dense(32, activation="relu", name="decision")(combined)
    combined = layers.Dropout(.1, name="decision_dropout")(combined)
    output = layers.Dense(1, activation="sigmoid", name="ct_probability")(combined)
    return tf.keras.Model(inputs, output, name="event_position_gru")


def train_function(model, tf):
    optimizer = tf.keras.optimizers.Adam(learning_rate=.001)
    optimizer.build(model.trainable_variables)

    @tf.function(input_signature=[input_signature(tf, state_input_width(model)), tf.TensorSpec((None,), tf.float32),
                                 tf.TensorSpec((None,), tf.float32)])
    def step(inputs, y, weights):
        with tf.GradientTape() as tape:
            p = model(inputs, training=True)
            losses = tf.keras.losses.binary_crossentropy(y[:, None], p)
            # Weights have mean one over the training fold, not per batch.
            loss = tf.reduce_mean(losses * weights)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss
    return step


def permutations(encoded, seed):
    rng = np.random.default_rng(seed)
    result = np.tile(np.arange(11), (int(encoded.round_ids.max()) + 1, 1))
    for row in result:
        row[1:6], row[6:11] = rng.permutation(np.arange(1, 6)), rng.permutation(np.arange(6, 11))
    return result


def epoch_fit(model, encoded, y, weights, fit_indices, step, epoch, batch_size, seed):
    mapping = permutations(encoded, seed + epoch * 1009)
    loss_sum, count = 0., 0
    for index in batches(encoded, fit_indices, batch_size, shuffle=True, seed=seed + epoch):
        loss = float(step(encoded.inputs(index, mapping), y[index], weights[index]).numpy())
        loss_sum += loss * len(index)
        count += len(index)
    return loss_sum / count


def validation_fit(model, encoded, y, train_w, val_w, fit, val, args, tf, label):
    step = train_function(model, tf)
    predict = prediction_function(model, tf)
    best_score, best_epoch, best_weights, stale = float("inf"), 0, None, 0
    history = []
    start = time.monotonic()
    for epoch in range(1, args.max_epochs + 1):
        loss = epoch_fit(model, encoded, y, train_w, fit, step, epoch, args.batch_size, args.seed)
        p = predict_encoded(model, encoded, val, args.batch_size, tf, predict_fn=predict)
        score = float(brier_score_loss(y[val], p, sample_weight=val_w))
        history.append({"epoch": epoch, "weighted_training_loss": loss,
                        "validation_round_weighted_brier": score})
        print(f"{label}, epoch {epoch}: loss={loss:.4f}, validation Brier={score:.5f}", flush=True)
        if score < best_score - .0001:
            best_score, best_epoch, best_weights, stale = score, epoch, model.get_weights(), 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.set_weights(best_weights)
    return {"best_epoch": best_epoch, "best_round_weighted_brier": best_score,
            "elapsed_seconds": time.monotonic() - start, "epochs": history}


def summarize_lengths(encoded):
    values = encoded.full_lengths
    return {"states": len(values), "mean": float(values.mean()), "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)), "max": int(values.max()),
            "truncated_states": int((values > encoded.categoricals.shape[1]).sum()),
            "truncated_fraction": float((values > encoded.categoricals.shape[1]).mean())}


def check_inputs(states, events, state_features=None):
    state_features = STATE_FEATURES if state_features is None else state_features
    if states.duplicated(["demo_sha256", "tick"]).any():
        raise ValueError("Duplicate state keys")
    train, test, _ = split_stage_states(states)
    active = states[states.split.isin(["train", "test"])]
    active_events = events[events.split.isin(["train", "test"])]
    if not np.isfinite(active[state_features].to_numpy(dtype=float)).all():
        raise ValueError("Invalid active state features")
    if set(train.demo_sha256) & set(test.demo_sha256):
        raise ValueError("Training/test demo overlap")
    left = active[["demo_sha256", "round", "split"]].drop_duplicates()
    right = active_events[["demo_sha256", "round", "split"]].drop_duplicates()
    if set(map(tuple, left.to_numpy())) != set(map(tuple, right.to_numpy())):
        raise ValueError("Events and states have different round/split membership")
    return train, test


def benchmark(train, events, args, tf):
    demo_names = sorted(train.demo_filename.unique())[:3]
    if len(demo_names) < 3:
        raise ValueError("Benchmark requires three training demos")
    fitting = train[train.demo_filename.isin(demo_names[:2])].iloc[:512]
    validating = train[train.demo_filename.eq(demo_names[2])].iloc[:256]
    subset = pd.concat([fitting, validating], ignore_index=True)
    fit = np.arange(len(fitting))
    val = np.arange(len(fitting), len(subset))
    fitting = subset.iloc[fit]
    selected_events = events[events.demo_sha256.isin(set(fitting.demo_sha256))]
    tokenizer = EventTokenizer(args.max_events, state_features=args.state_features).fit(fitting, selected_events)
    encoded = tokenizer.transform(subset, events)
    model = make_model(tokenizer, tf, args.units, args.seed)
    args.max_epochs = min(2, args.max_epochs)
    y = subset.ct_win.to_numpy(dtype=np.float32)
    train_w = np.ones(len(subset), np.float32)
    train_w[fit] = round_weights(fitting).astype(np.float32)
    result = validation_fit(model, encoded, y, train_w, round_weights(subset.iloc[val]), fit, val, args, tf, "Benchmark")
    print(json.dumps({"benchmark_only": True, "test_accessed": False,
                      "parameters": model.count_params(), "lengths": summarize_lengths(encoded),
                      "fit_demos": demo_names[:2], "validation_demo": demo_names[2],
                      "timing": result}, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--baseline-dir", type=Path,
                        help="Directory with matching saved tabular models; never refitted here")
    parser.add_argument("--feature-set", choices=["original", "equipment", "tactical"], default="original")
    parser.add_argument("--max-events", type=int, default=256)
    parser.add_argument("--units", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    stage_dir = args.dataset_dir.resolve()
    dataset_dir = stage_dir
    if args.feature_set != "original":
        dataset_dir /= args.feature_set
    args.states = args.states or dataset_dir / "position_states.parquet"
    args.events = args.events or stage_dir / "events/events.parquet"
    args.output_dir = args.output_dir or dataset_dir / "event_gru"
    args.baseline_dir = args.baseline_dir or (dataset_dir / "classic" if args.feature_set != "original" else ROOT)
    if (args.feature_set == "equipment"
            and args.output_dir.resolve() == (ROOT / "data/position_dataset_50/event_gru").resolve()):
        parser.error("Use a separate output directory for the equipment GRU")
    if stage_dir != DEFAULT_DATASET and not args.output_dir.resolve().is_relative_to(stage_dir):
        parser.error("New stage outputs must stay inside its own dataset directory")
    args.state_features = feature_sets(args.feature_set)[1]
    if min(args.max_epochs, args.patience, args.batch_size, args.units) < 1 or not 2 <= args.folds <= 41:
        parser.error("Positive training settings and at least two folds are required")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.keras.utils.set_random_seed(args.seed)
    tf.config.experimental.enable_op_determinism()
    states, events = pd.read_parquet(args.states), pd.read_parquet(args.events)
    train, test = check_inputs(states, events, args.state_features)
    _, _, reserved = split_stage_states(states)
    zones_sha = None
    if args.feature_set == "tactical":
        zones_sha = digest(ROOT / "mirage_zones.json")
        if json.loads((dataset_dir / "feature_manifest.json").read_text(encoding="utf-8"))["zones_sha256"] != zones_sha:
            raise ValueError("Tactical dataset and semantic-zone geometry differ")
    train_events = events[events.split.eq("train")].copy()
    if args.benchmark:
        benchmark(train, train_events, args, tf)
        return
    # Fail before any neural fit if the intended comparison artifacts are absent
    # or belong to another dataset. Reading these models is not test inference.
    baseline_variants = [("С позициями", "position_model.joblib")] if args.feature_set == "tactical" else [
        ("Без позиций", "position_baseline_model.joblib"), ("С позициями", "position_model.joblib")]
    for _, filename in baseline_variants:
        bundle = joblib.load(args.baseline_dir / filename)
        if bundle.get("dataset_sha256") != digest(args.states):
            raise ValueError("Saved tabular baseline uses a different dataset")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "schema_version": 1, "dataset_sha256": digest(args.states), "events_sha256": digest(args.events),
        "architecture": {"gru_units": args.units, "event_projection": 32, "state_dense": 32,
                         "decision_dense": 32, "dropout": .1, "max_events": args.max_events},
        "training": {"optimizer": "Adam", "learning_rate": .001, "loss": "binary crossentropy",
                     "max_epochs": args.max_epochs, "patience": args.patience, "min_delta": .0001,
                     "folds": args.folds, "seed": args.seed, "batch_size": args.batch_size,
                     "weights": "equal total weight per round", "epoch_selection": "median best training-CV epoch",
                     "selection_metric": "round-weighted validation Brier", "participant_augmentation": "within-side round-consistent permutations"},
        "causality": "event tick <= query tick; event corpus excludes terminal outcomes; right-padding mask; no identities",
        "test_policy": "9 reused control demos; no test tuning; same 3948 anchors as the saved 50-demo tabular models",
        "train_demo_sha256": sorted(train.demo_sha256.unique()),
        "test_demo_sha256": sorted(test.demo_sha256.unique()),
        "runtime": {"tensorflow": tf.__version__, "keras": tf.keras.__version__, "numpy": np.__version__},
    }
    if args.feature_set != "original":
        protocol.update(feature_set=args.feature_set, state_features=args.state_features,
                        baseline_dir=args.baseline_dir.resolve().relative_to(ROOT).as_posix(),
                        source_state_dataset_sha256=digest(stage_dir / "position_states.parquet"))
    if stage_dir != DEFAULT_DATASET or reserved["demos"]:
        protocol.update(dataset_dir=stage_dir.relative_to(ROOT).as_posix(), reserved_holdout=reserved,
                        test_policy="Reused monitoring demos; reserved holdout excluded until all models are frozen")
    if args.feature_set == "tactical":
        protocol["test_policy"] = "Both 9-demo and 5-demo sets were previously viewed monitoring sets; neither enters fit/CV; five scored only after all tactical families freeze"
        protocol["reserved_holdout"]["previously_evaluated_monitoring"] = True
        protocol.update(zones_sha256=zones_sha, feature_manifest_sha256=digest(dataset_dir / "feature_manifest.json"),
                        source_state_dataset_sha256=digest(stage_dir / "equipment/position_states.parquet"))
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Existing experiment has different settings/data; use another --output-dir")
    if (out / "metrics.json").exists():
        raise ValueError("Completed experiment already exists; preserve it and use another --output-dir")
    write_json(protocol_path, protocol)  # Frozen before validation and test inference.
    started = time.monotonic()
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    splits = list(splitter.split(train[args.state_features], train.ct_win, train.demo_filename))
    y = train.ct_win.to_numpy(dtype=np.float32)
    oof = np.full(len(train), np.nan)
    folds, epochs = [], []
    for fold, (fit, val) in enumerate(splits, start=1):
        fold_dir = out / f"fold_{fold}"
        fold_dir.mkdir(exist_ok=True)
        checkpoint = fold_dir / "validation_predictions.parquet"
        history_path = fold_dir / "history.json"
        fit_names, val_names = set(train.iloc[fit].demo_filename), set(train.iloc[val].demo_filename)
        assert fit_names.isdisjoint(val_names) and (fit_names | val_names).isdisjoint(set(test.demo_filename))
        if checkpoint.exists() and history_path.exists():
            saved = pd.read_parquet(checkpoint)
            if saved.row_index.tolist() != val.tolist():
                raise ValueError("Fold resume rows do not match the frozen partition")
            oof[val] = saved.ct_probability.to_numpy()
            result = json.loads(history_path.read_text(encoding="utf-8"))
            print(f"Resume completed fold {fold}", flush=True)
        else:
            tf.keras.backend.clear_session()
            gc.collect()
            fitting = train.iloc[fit]
            fitting_events = train_events[train_events.demo_filename.isin(fit_names)]
            tokenizer = EventTokenizer(args.max_events, state_features=args.state_features).fit(fitting, fitting_events)
            tokenizer.save(fold_dir)
            encoded = tokenizer.transform(train, train_events)
            train_w = np.ones(len(train), np.float32)
            train_w[fit] = round_weights(fitting).astype(np.float32)
            model = make_model(tokenizer, tf, args.units, args.seed + fold)
            result = validation_fit(model, encoded, y, train_w, round_weights(train.iloc[val]),
                                    fit, val, args, tf, f"Fold {fold}/{args.folds}")
            oof[val] = predict_encoded(model, encoded, val, args.batch_size, tf)
            result["validation_context"] = summarize_lengths(encoded)
            saved = train.iloc[val][["demo_filename", "demo_sha256", "round", "tick", "ct_win"]].copy()
            saved["row_index"], saved["ct_probability"] = val, oof[val]
            saved.to_parquet(checkpoint, index=False)
            write_json(history_path, result)
            del model, encoded, tokenizer
        epochs.append(result["best_epoch"])
        folds.append({"fold": fold, "train_demos": sorted(fit_names), "validation_demos": sorted(val_names), **result})
    if not np.isfinite(oof).all():
        raise ValueError("Missing validation predictions")
    final_epochs = max(1, int(np.median(epochs)))
    # All choices are finalized before the test feature matrix is constructed.
    write_json(out / "validation_selection.json", {"fold_best_epochs": epochs,
               "final_epochs": final_epochs, "test_used_for_selection": False,
               "oof_metrics": evaluate(train.ct_win, oof, round_weights(train))})
    tf.keras.backend.clear_session()
    gc.collect()
    tokenizer = EventTokenizer(args.max_events, state_features=args.state_features).fit(train, train_events)
    tokenizer.save(out)
    encoded = tokenizer.transform(train, train_events)
    context = summarize_lengths(encoded)
    model = make_model(tokenizer, tf, args.units, args.seed)
    step = train_function(model, tf)
    final_history = []
    all_rows = np.arange(len(train))
    weights = round_weights(train).astype(np.float32)
    for epoch in range(1, final_epochs + 1):
        loss = epoch_fit(model, encoded, y, weights, all_rows, step, epoch, args.batch_size, args.seed)
        final_history.append({"epoch": epoch, "weighted_training_loss": loss})
        print(f"Final fit epoch {epoch}/{final_epochs}: loss={loss:.4f}", flush=True)
    model.save(out / "model.keras")
    parameters = model.count_params()
    del encoded
    gc.collect()
    encoded_test = tokenizer.transform(test, events[events.split.eq("test")])
    probability = predict_encoded(model, encoded_test, batch_size=args.batch_size, tf=tf)
    result = {"algorithm": ALGORITHM, **evaluate(test.ct_win, probability, round_weights(test)),
              "validation": {"round_weighted_brier": float(brier_score_loss(train.ct_win, oof, sample_weight=round_weights(train))),
                             "folds": folds}, "test_cohorts": cohort_metrics(test, probability), "per_demo": {}}
    for name, subset in test.groupby("demo_filename", sort=True):
        result["per_demo"][name] = evaluate(subset.ct_win, probability[subset.index], round_weights(subset))
    first = test.sort_values("tick").drop_duplicates(["demo_sha256", "round"])
    result["round_start_accuracy"] = float(np.mean((probability[first.index] >= .5) == first.ct_win.to_numpy()))
    result["round_start_brier"] = float(brier_score_loss(first.ct_win, probability[first.index]))
    result["phases"] = {label: evaluate(test.loc[mask, "ct_win"], probability[mask], round_weights(test.loc[mask]))
        for label, mask in [("5v5", test.ct_alive.eq(5) & test.t_alive.eq(5)),
                            ("preplant", test.bomb_planted.eq(0)), ("postplant", test.bomb_planted.eq(1))] if mask.any()}
    metadata = ["demo_filename", "demo_sha256", "split", "cohort", "round", "tick", "ct_win"]
    saved = test[metadata].copy()
    saved["ct_probability"], saved["variant"], saved["algorithm"] = probability, VARIANT, ALGORITHM
    saved.to_parquet(out / "test_predictions.parquet", index=False)
    saved_validation = train[metadata].copy()
    saved_validation["ct_probability"] = oof
    saved_validation.to_parquet(out / "validation_predictions.parquet", index=False)
    baselines = {}
    for name, filename in baseline_variants:
        bundle = joblib.load(args.baseline_dir / filename)
        if bundle["dataset_sha256"] != protocol["dataset_sha256"]:
            raise ValueError("Saved tabular baseline uses a different dataset")
        baseline_p = bundle["model"].predict_proba(test[bundle["features"]])[:, list(bundle["model"].classes_).index(1)]
        baselines[name] = {"algorithm": bundle["metrics"]["algorithm"],
                           **evaluate(test.ct_win, baseline_p, round_weights(test)),
                           "test_cohorts": cohort_metrics(test, baseline_p), "artifact_sha256": digest(args.baseline_dir / filename)}
    report = {"schema_version": 1, "data_file": args.states.resolve().relative_to(ROOT).as_posix(),
              "dataset_sha256": protocol["dataset_sha256"], "events_sha256": protocol["events_sha256"],
              "train_demos": int(train.demo_sha256.nunique()), "test_demos": int(test.demo_sha256.nunique()), "train_states": len(train), "test_states": len(test),
              "train_rounds": len(train[["demo_sha256", "round"]].drop_duplicates()),
              "test_rounds": len(test[["demo_sha256", "round"]].drop_duplicates()),
              "models": {VARIANT: result}, "baselines": baselines,
              "context": {"max_events": args.max_events, "train": context, "test": summarize_lengths(encoded_test)},
              "training": {"final_epochs": final_epochs, "parameters": parameters,
                           "elapsed_seconds": time.monotonic() - started, "folds": args.folds,
                           "test_used_for_selection": False},
              "evaluation": {"unit": "same 3948 five-second anchors, grouped whole-demo train/test",
                             "selection": "fixed small architecture; early stopping and final epoch selected only from train CV",
                             "limitation": "Reused 9-demo monitoring test; added event information and neural architecture are compared jointly, not an isolated order ablation"}}
    if args.feature_set != "original":
        report.update(feature_set=args.feature_set, state_features=args.state_features,
                      baseline_dir=args.baseline_dir.resolve().relative_to(ROOT).as_posix(),
                      source_state_dataset_sha256=protocol["source_state_dataset_sha256"],
                      snapshot_keys_sha256=snapshot_keys_sha256(states),
                      test_snapshot_keys_sha256=snapshot_keys_sha256(test))
    if stage_dir != DEFAULT_DATASET or reserved["demos"]:
        report.update(dataset_dir=stage_dir.relative_to(ROOT).as_posix(), reserved_holdout=reserved)
        report.update(dataset_demos=int(states.demo_sha256.nunique()), dataset_states=len(states),
                      holdout_demos=reserved["demos"], holdout_states=reserved["states"])
        report["evaluation"]["unit"] = f"same {len(test)} monitoring anchors, grouped whole-demo train/test; holdout reserved"
    if args.feature_set == "tactical":
        report["evaluation"]["limitation"] = "Both nine-demo and five-demo evaluation sets are reused monitoring sets, not fresh holdouts"
        report.update(zones_sha256=zones_sha, feature_manifest_sha256=protocol["feature_manifest_sha256"], holdout_reused=True)
    write_json(out / "training_history.json", {"folds": folds, "final": final_history})
    write_json(out / "metrics.json", report)
    print(json.dumps({"algorithm": ALGORITHM, "accuracy": result["accuracy"], "brier": result["brier"],
                      "context": report["context"], "training": report["training"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
