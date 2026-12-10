"""Frozen train-only tactical GRU search; monitoring inference is external.

All candidate selection and epoch selection use the same whole-demo training
folds. Earlier data, models and scores are never replaced.
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss

from event_gru_predictor import (EventGRUPredictor, input_signature, predict_encoded,
                                 prediction_function, state_input_width)
from event_tokenizer import EventTokenizer
from train_event_gru import epoch_fit, summarize_lengths
from train_position_model import round_weights

ROOT = Path(__file__).resolve().parent


def make_model(tokenizer, tf, candidate, settings, seed):
    """Standard Keras-only graph, compatible with EventGRUPredictor.load()."""
    tf.keras.utils.set_random_seed(seed)
    layers = tf.keras.layers
    l2 = float(candidate["l2"])
    regularizer = tf.keras.regularizers.L2(l2) if l2 else None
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
    events = layers.Concatenate(name="event_fields")([*embeddings, inputs["event_numbers"]])
    events = layers.Dense(settings["event_projection"], activation="tanh", kernel_regularizer=regularizer,
                          name="event_projection")(events)
    mask = tf.keras.ops.not_equal(inputs["event_type"], 0)
    memory = layers.GRU(int(candidate["units"]), kernel_regularizer=regularizer,
                        recurrent_regularizer=None, bias_regularizer=None,
                        dropout=0., recurrent_dropout=0., name="event_memory")(events, mask=mask)
    memory = layers.Dropout(float(candidate["dropout"]), name="memory_dropout")(memory)
    snapshot = layers.Dense(settings["state_dense"], activation="relu", kernel_regularizer=regularizer,
                            name="position_state")(inputs["state"])
    combined = layers.Concatenate(name="history_and_state")([memory, snapshot])
    combined = layers.Dense(settings["decision_dense"], activation="relu", kernel_regularizer=regularizer,
                            name="decision")(combined)
    combined = layers.Dropout(float(candidate["dropout"]), name="decision_dropout")(combined)
    output = layers.Dense(1, activation="sigmoid", name="ct_probability")(combined)
    model = tf.keras.Model(inputs, output, name="tactical_tuned_event_gru")
    if state_input_width(model) != 138 or len(model.losses) != (4 if l2 else 0):
        raise ValueError("Unexpected tactical GRU state width or regularization graph")
    return model


def train_function(model, tf, learning_rate):
    optimizer = tf.keras.optimizers.Adam(learning_rate=float(learning_rate))
    optimizer.build(model.trainable_variables)

    @tf.function(input_signature=[input_signature(tf, state_input_width(model)), tf.TensorSpec((None,), tf.float32),
                                 tf.TensorSpec((None,), tf.float32)])
    def step(inputs, y, weights):
        with tf.GradientTape() as tape:
            probability = model(inputs, training=True)
            data_loss = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y[:, None], probability) * weights)
            # Keras L2 is coefficient * sum(kernel**2). The four hidden/input
            # kernel terms enter the actual optimized loss, not only reporting.
            regularization = tf.add_n(model.losses) if model.losses else tf.constant(0., tf.float32)
            loss = data_loss + regularization
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss
    return step


def validation_fit(model, tokenizer, encoded, train, fit, val, candidate, settings, evaluation, tf, label, seed):
    from tuning_common import epoch_improved
    y = train.ct_win.to_numpy(dtype=np.float32)
    weights = np.ones(len(train), dtype=np.float32)
    weights[fit] = round_weights(train.iloc[fit]).astype(np.float32)
    validation_weights = round_weights(train.iloc[val])
    step = train_function(model, tf, candidate["learning_rate"])
    predict = prediction_function(model, tf)
    best_accuracy, best_brier, best_epoch = -float("inf"), float("inf"), 0
    best_weights, stale, history = None, 0, []
    started = time.monotonic()
    for epoch in range(1, int(settings["max_epochs"]) + 1):
        loss = epoch_fit(model, encoded, y, weights, fit, step, epoch, int(settings["batch_size"]), seed)
        probability = predict_encoded(model, encoded, val, int(settings["batch_size"]), tf, predict_fn=predict)
        accuracy = float(accuracy_score(y[val], probability >= evaluation["threshold"]))
        brier = float(brier_score_loss(y[val], probability, sample_weight=validation_weights))
        improved = epoch_improved(accuracy, brier, best_accuracy, best_brier)
        history.append({"epoch": epoch, "weighted_training_total_loss": loss, "validation_accuracy": accuracy,
                        "validation_round_weighted_brier": brier, "improved": bool(improved)})
        print(f"{label} epoch{epoch}: loss={loss:.5f}, val_accuracy={accuracy:.6f}, val_weighted_brier={brier:.6f}", flush=True)
        if improved:
            best_accuracy, best_brier, best_epoch = accuracy, brier, epoch
            best_weights, stale = model.get_weights(), 0
        else:
            stale += 1
        if stale >= int(settings["patience"]):
            break
    if best_weights is None:
        raise ValueError("No finite best epoch selected")
    model.set_weights(best_weights)
    return {"best_epoch": best_epoch, "best_accuracy": best_accuracy, "best_round_weighted_brier": best_brier,
            "epochs": history, "elapsed_seconds": time.monotonic() - started,
            "context": summarize_lengths(encoded), "fit_tokenizer_train_demos": sorted(train.iloc[fit].demo_sha256.unique().tolist()),
            "validation_demos": sorted(train.iloc[val].demo_sha256.unique().tolist()), "seed": seed}


def main():
    from tuning_common import (DEFAULT_PLAN, METADATA, candidate_parameters, digest, evaluate,
                                finish_training, freeze_protocol, load_context, load_train_events,
                                prediction_rows, read_json, save_selection, write_json)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--prepare-only", action="store_true", help="Check inputs and architecture budget without TensorFlow or fitting")
    args = parser.parse_args()
    context = load_context(args.plan)
    candidates, settings = context.candidates("event_gru"), context.settings("event_gru")
    expected = {"max_epochs": 20, "patience": 4, "batch_size": 128, "max_events": 256,
                "event_projection": 32, "state_dense": 32, "decision_dense": 32}
    if len(candidates) != 3 or any(settings.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected the frozen three-candidate 5-fold GRU budget")
    for candidate in candidates:
        parameters = candidate_parameters(candidate)
        if (set(parameters) != {"units", "learning_rate", "dropout", "l2"}
                or int(candidate["units"]) not in {16, 32, 64}
                or not 0 <= candidate["dropout"] < 1 or candidate["learning_rate"] <= 0 or candidate["l2"] < 0):
            raise ValueError("Unexpected/unsupported GRU candidate parameters")
    if args.prepare_only:
        print(json.dumps({"status": "prepared_without_fit", "plan_sha256": context.plan_sha256,
                          "features": len(context.features), "state_input_width": len(context.features) + 2,
                          "train_states": len(context.train), "candidates": candidates,
                          "cv_fits_max": 15, "max_epochs": 20, "monitoring_inference_performed": False}, indent=2), flush=True)
        return
    # Enforce the agreed sequential CPU schedule before importing TensorFlow.
    lr_complete_path = context.directory("classic") / "training_complete.json"
    if not lr_complete_path.exists() or read_json(lr_complete_path)["plan_sha256"] != context.plan_sha256:
        raise ValueError("Finish the selected LR search for this exact plan before fitting GRU")
    for name, expected_digest in read_json(lr_complete_path)["artifacts"].items():
        if digest(context.directory("classic") / name) != expected_digest:
            raise ValueError("Selected LR artifacts changed before the GRU phase")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    runtime = {"tensorflow": tf.__version__, "keras": tf.keras.__version__, "numpy": np.__version__,
               "trainer_sha256": digest(Path(__file__)), "tokenizer_code_sha256": digest(ROOT / "event_tokenizer.py"),
               "model_implementation": {"state_input_width": 138, "embedding_dimensions":
                    {"event_type": 16, "weapon": 8, "grenade": 4, "side": 4, "actor": 4, "target": 4},
                    "hidden_activations": {"event_projection": "tanh", "position_state": "relu", "decision": "relu"},
                    "l2_kernels": ["event_projection.kernel", "event_memory.cell.kernel", "position_state.kernel", "decision.kernel"],
                    "regularization_in_optimized_loss": True, "mask": "event_type != PAD(0)", "recurrent_dropout": 0}}
    out, protocol = freeze_protocol(context, "event_gru", runtime=runtime)
    del protocol
    train = context.train
    train_events = load_train_events(context)
    splits = context.splits()
    train_hashes = set(train.demo_sha256)
    if len(splits) != 5 or len(context.features) != 136 or not set(train_events.demo_sha256) <= train_hashes:
        raise ValueError("Unexpected training-only fold/event contract")
    y = train.ct_win.to_numpy(dtype=np.float32)
    results = {}
    started = time.monotonic()
    for plan_order, candidate in enumerate(candidates):
        candidate_dir = out / "candidates" / candidate["id"]
        candidate_dir.mkdir(parents=True, exist_ok=True)
        oof = np.full(len(train), np.nan, dtype=np.float64)
        coverage = np.zeros(len(train), dtype=np.int8)
        folds = []
        for fold, (fit, val) in enumerate(splits, start=1):
            context.assert_frozen()
            fold_dir = candidate_dir / f"fold_{fold}"
            fold_dir.mkdir(exist_ok=True)
            checkpoint, history_path = fold_dir / "validation_predictions.parquet", fold_dir / "history.json"
            model_path = fold_dir / "model.keras"
            fit_hashes, val_hashes = set(train.iloc[fit].demo_sha256), set(train.iloc[val].demo_sha256)
            if fit_hashes & val_hashes or fit_hashes | val_hashes != train_hashes:
                raise ValueError("Whole-demo fold partition is invalid")
            if checkpoint.exists() and history_path.exists() and model_path.exists():
                saved, history = pd.read_parquet(checkpoint), read_json(history_path)
                if saved.row_index.tolist() != val.tolist() or history["candidate_parameters"] != candidate_parameters(candidate):
                    raise ValueError("Completed fold does not match its frozen split/configuration")
                pd.testing.assert_frame_equal(saved[METADATA].reset_index(drop=True), train.iloc[val][METADATA].reset_index(drop=True), check_exact=True)
                for name, expected_digest in history["artifacts"].items():
                    if digest(fold_dir / name) != expected_digest:
                        raise ValueError("Saved GRU fold artifact changed")
                oof[val] = saved.ct_probability.to_numpy()
                print(f"Resume {candidate['id']} fold{fold}/5", flush=True)
            else:
                tf.keras.backend.clear_session()
                gc.collect()
                fitting = train.iloc[fit]
                fitting_events = train_events.loc[train_events.demo_sha256.isin(fit_hashes)]
                tokenizer = EventTokenizer(settings["max_events"], state_features=context.features).fit(fitting, fitting_events)
                tokenizer.save(fold_dir)
                # Transform is read-only and causal. Vocabulary and all138
                # scaling statistics were fitted exclusively on fit rows/events.
                encoded = tokenizer.transform(train, train_events)
                seed = 42 + fold
                model = make_model(tokenizer, tf, candidate, settings, seed)
                history = validation_fit(model, tokenizer, encoded, train, fit, val, candidate, settings,
                                         context.plan["evaluation"], tf, f"{candidate['id']} fold{fold}/5", seed)
                oof[val] = predict_encoded(model, encoded, val, int(settings["batch_size"]), tf)
                model.save(model_path)
                prediction_rows(train.iloc[val], oof[val], val).to_parquet(checkpoint, index=False)
                history.update({"candidate_parameters": candidate_parameters(candidate), "parameters": model.count_params(),
                                "artifacts": {name: digest(fold_dir / name) for name in
                                    ["model.keras", "tokenizer.json", "state_scaler.npz", "validation_predictions.parquet"]}})
                write_json(history_path, history)
                del model, encoded, tokenizer
                gc.collect()
            coverage[val] += 1
            folds.append({"fold": fold, **history})
        if not np.isfinite(oof).all() or not np.all(coverage == 1):
            raise ValueError("Incomplete or repeated GRU OOF coverage")
        result = {**evaluate(train.ct_win, oof, round_weights(train)), "parameters": candidate_parameters(candidate),
                  "plan_order": plan_order, "folds": folds}
        results[candidate["id"]] = result
        prediction_rows(train, oof).to_parquet(candidate_dir / "validation_predictions.parquet", index=False)
        write_json(candidate_dir / "validation_metrics.json", result)
        print(f"Candidate {candidate['id']}: pooled_accuracy={result['accuracy']:.6f}, weighted_brier={result['round_weighted_brier']:.6f}", flush=True)
    # Freeze the pooled training OOF choice and final epoch count before final
    # fit. Neither monitoring set has been transformed or predicted anywhere.
    selection = save_selection(context, "event_gru", results)
    selected_id = selection["selected_candidate"]
    selected = next(candidate for candidate in candidates if candidate["id"] == selected_id)
    saved_oof = pd.read_parquet(out / "candidates" / selected_id / "validation_predictions.parquet")
    saved_oof.to_parquet(out / "validation_predictions.parquet", index=False)
    context.assert_frozen()
    tf.keras.backend.clear_session()
    gc.collect()
    tokenizer = EventTokenizer(settings["max_events"], state_features=context.features).fit(train, train_events)
    tokenizer.save(out)
    encoded = tokenizer.transform(train, train_events)
    context_summary = summarize_lengths(encoded)
    model = make_model(tokenizer, tf, selected, settings, 42)
    step = train_function(model, tf, selected["learning_rate"])
    indices, weights, final_history = np.arange(len(train)), round_weights(train).astype(np.float32), []
    for epoch in range(1, int(selection["final_epochs"]) + 1):
        loss = epoch_fit(model, encoded, y, weights, indices, step, epoch, int(settings["batch_size"]), 42)
        final_history.append({"epoch": epoch, "weighted_training_total_loss": loss})
        print(f"Final {selected_id} epoch{epoch}/{selection['final_epochs']}: loss={loss:.5f}", flush=True)
    model.save(out / "model.keras")
    parameters = model.count_params()
    # Verify portable model/tokenizer loading on training rows only.
    probe = train.iloc[:32].reset_index(drop=True)
    expected_probability = predict_encoded(model, encoded, np.arange(len(probe)), int(settings["batch_size"]), tf)
    reloaded = EventGRUPredictor(out)
    actual_probability = reloaded.predict(probe, train_events)
    if not np.allclose(expected_probability, actual_probability, rtol=1e-5, atol=1e-6):
        raise ValueError("Saved GRU and EventGRUPredictor reload disagree")
    training = {"final_epochs": int(selection["final_epochs"]), "parameters": parameters,
                "elapsed_seconds": time.monotonic() - started, "folds": 5, "candidate_count": len(candidates),
                "cv_fits": 15, "final_fits": 1, "model_count": 16, "test_used_for_selection": False,
                "monitoring_inference_performed": False}
    training_result = {"family": "event_gru", "plan_sha256": context.plan_sha256, **context.hashes,
                       "selected_candidate": selected_id, "selected_parameters": candidate_parameters(selected),
                       "training": training, "final_history": final_history, "context": context_summary,
                       "reload_training_probe_max_absolute_difference": float(np.max(np.abs(expected_probability - actual_probability))),
                       "validation": selection["validation"], "monitoring_inference_performed": False}
    write_json(out / "training_result.json", training_result)
    complete = finish_training(context, "event_gru", selection, algorithm="GRU + события и позиции", training=training)
    complete["artifacts"]["training_result.json"] = digest(out / "training_result.json")
    write_json(out / "training_complete.json", complete)
    print(json.dumps({"status": "TRAINING_COMPLETE_NO_MONITORING_INFERENCE", "selected_candidate": selected_id,
                      "final_epochs": selection["final_epochs"], "accuracy": selection["validation"]["accuracy"],
                      "round_weighted_brier": selection["validation"]["round_weighted_brier"], "training": training}, indent=2), flush=True)


if __name__ == "__main__":
    main()
