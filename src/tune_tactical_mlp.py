"""Select a frozen MLP configuration by train-only grouped OOF accuracy."""

import argparse
import gc
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from state_mlp import StateMLPPredictor, predict_scaled, prediction_function
from tuning_common import (DEFAULT_PLAN, candidate_parameters, digest, epoch_improved, evaluate, finish_training,
    fit_scaler, freeze_protocol, load_context, prediction_rows, read_json, round_weights, save_selection, write_json)


def make_model(candidate, features, tf, seed):
    tf.keras.utils.set_random_seed(seed)
    layers = [tf.keras.layers.Input((len(features),), name="state")]
    for index, width in enumerate(candidate["widths"]):
        layers.append(tf.keras.layers.Dense(width, activation="relu", name=f"hidden_{index + 1}",
            kernel_regularizer=tf.keras.regularizers.L2(candidate["l2"])))
        if index == 0:
            layers.append(tf.keras.layers.Dropout(candidate["dropout"], name="state_dropout"))
    layers.append(tf.keras.layers.Dense(1, activation="sigmoid", name="ct_probability"))
    return tf.keras.Sequential(layers, name=candidate["id"])


def train_function(model, candidate, tf):
    optimizer = tf.keras.optimizers.Adam(learning_rate=candidate["learning_rate"])
    optimizer.build(model.trainable_variables)
    @tf.function(input_signature=[tf.TensorSpec((None, int(model.input_shape[-1])), tf.float32),
        tf.TensorSpec((None,), tf.float32), tf.TensorSpec((None,), tf.float32)])
    def step(x, y, weights):
        with tf.GradientTape() as tape:
            probability = model(x, training=True)
            losses = tf.keras.losses.binary_crossentropy(y[:, None], probability)
            loss = tf.reduce_mean(losses * weights)
            if model.losses:
                loss += tf.add_n(model.losses)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss
    return step


def epoch_fit(x, y, weights, step, epoch, seed, batch_size):
    order = np.random.default_rng(seed + epoch).permutation(len(x))
    total = 0.
    for start in range(0, len(x), batch_size):
        index = order[start:start + batch_size]
        loss = float(step(x[index], y[index], weights[index]).numpy())
        if not np.isfinite(loss):
            raise ValueError("Non-finite tuned MLP loss")
        total += loss * len(index)
    return total / len(x)


def fit_fold(model, candidate, x_fit, y_fit, fit_weights, x_val, y_val, val_weights, settings, seed, tf, label):
    step, predict = train_function(model, candidate, tf), prediction_function(model, tf, int(model.input_shape[-1]))
    best_accuracy, best_brier, best_epoch, best_weights, stale = -float("inf"), float("inf"), 0, None, 0
    history, started = [], time.monotonic()
    for epoch in range(1, settings["max_epochs"] + 1):
        loss = epoch_fit(x_fit, y_fit, fit_weights, step, epoch, seed, settings["batch_size"])
        probability = predict_scaled(x_val, predict, settings["batch_size"])
        accuracy = float(np.mean((probability >= .5) == y_val))
        brier = float(brier_score_loss(y_val, probability, sample_weight=val_weights))
        history.append({"epoch": epoch, "weighted_training_loss_with_l2": loss,
            "validation_accuracy": accuracy, "validation_round_weighted_brier": brier})
        if epoch_improved(accuracy, brier, best_accuracy, best_brier):
            best_accuracy, best_brier, best_epoch, best_weights, stale = accuracy, brier, epoch, model.get_weights(), 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0 or stale >= settings["patience"]:
            print(f"{label} epoch{epoch}: val accuracy={accuracy:.6f}, weighted Brier={brier:.6f}, best epoch={best_epoch}", flush=True)
        if stale >= settings["patience"]:
            break
    model.set_weights(best_weights)
    return predict_scaled(x_val, predict, settings["batch_size"]), {"best_epoch": best_epoch,
        "best_accuracy": best_accuracy, "best_round_weighted_brier": best_brier,
        "elapsed_seconds": time.monotonic() - started, "epochs": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    args = parser.parse_args()
    context = load_context(args.plan)
    # The scheduled order is LR -> GRU -> MLP, with no concurrent neural fits.
    previous_path = context.directory("event_gru") / "training_complete.json"
    if not previous_path.is_file():
        raise ValueError("The selected tuned GRU must finish before MLP training starts")
    previous = read_json(previous_path)
    if previous["plan_sha256"] != context.plan_sha256:
        raise ValueError("Selected GRU belongs to another tuning plan")
    for name, expected in previous["artifacts"].items():
        if digest(context.directory("event_gru") / name) != expected:
            raise ValueError("Selected GRU artifact changed before MLP tuning")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.experimental.enable_op_determinism()
    out, _ = freeze_protocol(context, "mlp", runtime={"tensorflow": tf.__version__, "keras": tf.keras.__version__,
        "numpy": np.__version__, "trainer_sha256": digest(__file__),
        "model_implementation": {"state_input_width": len(context.features), "hidden_activation": "relu",
            "output": "sigmoid P(CT)", "dropout": "one after first hidden Dense", "l2": "hidden Dense kernels",
            "regularization_in_optimized_loss": True}})
    settings, train, features = context.settings("mlp"), context.train, context.features
    splits, raw, y = context.splits(), train[features].to_numpy(np.float32), train.ct_win.to_numpy(np.float32)
    started, results, all_oof = time.monotonic(), {}, {}
    for order, candidate in enumerate(context.candidates("mlp")):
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
            if history_path.exists() and checkpoint.exists() and (folder / "state_scaler.npz").is_file():
                saved = pd.read_parquet(checkpoint)
                if saved.row_index.tolist() != val.tolist():
                    raise ValueError("Resumed MLP rows changed")
                oof[val], result = saved.ct_probability.to_numpy(), read_json(history_path)
            else:
                tf.keras.backend.clear_session()
                gc.collect()
                mean, scale = fit_scaler(fitting, features, folder / "state_scaler.npz")
                model = make_model(candidate, features, tf, 42 + fold)
                probability, result = fit_fold(model, candidate, (raw[fit] - mean) / scale, y[fit],
                    round_weights(fitting).astype(np.float32), (raw[val] - mean) / scale, y[val],
                    round_weights(validating), settings, 42 + fold, tf, f"{candidate['id']} fold{fold}/5")
                result.update(fold=fold, train_demos=sorted(fit_names), validation_demos=sorted(val_names),
                              seed=42 + fold, candidate_parameters=candidate_parameters(candidate))
                oof[val] = probability
                prediction_rows(validating, probability, val).to_parquet(checkpoint, index=False)
                write_json(history_path, result)
                del model
            folds.append({"fold": fold, "train_demos": sorted(fit_names), "validation_demos": sorted(val_names), **result})
        if not np.isfinite(oof).all():
            raise ValueError("Incomplete tuned MLP OOF predictions")
        results[candidate["id"]] = {"parameters": candidate_parameters(candidate), "plan_order": order,
            **evaluate(train.ct_win, oof, round_weights(train)), "folds": folds}
        all_oof[candidate["id"]] = oof
        prediction_rows(train, oof).to_parquet(candidate_dir / "validation_predictions.parquet", index=False)
        write_json(candidate_dir / "validation_metrics.json", results[candidate["id"]])
        score = results[candidate["id"]]
        print(f"MLP {candidate['id']}: pooled OOF accuracy={score['accuracy']:.6f}, weighted Brier={score['round_weighted_brier']:.6f}", flush=True)
    selection = save_selection(context, "mlp", results)
    candidate = next(item for item in context.candidates("mlp") if item["id"] == selection["selected_candidate"])
    tf.keras.backend.clear_session()
    gc.collect()
    mean, scale = fit_scaler(train, features, out / "state_scaler.npz")
    write_json(out / "feature_schema.json", {"schema_version": 1, "features": features, "state_width": len(features),
        "feature_set": "tactical", "experiment": "tuned", "zones_sha256": context.hashes["zones_sha256"],
        "plan_sha256": context.plan_sha256, "selected_candidate": selection["selected_candidate"]})
    model = make_model(candidate, features, tf, 42)
    x, weights = (raw - mean) / scale, round_weights(train).astype(np.float32)
    step, final_history = train_function(model, candidate, tf), []
    for epoch in range(1, selection["final_epochs"] + 1):
        loss = epoch_fit(x, y, weights, step, epoch, 42, settings["batch_size"])
        final_history.append({"epoch": epoch, "weighted_training_loss_with_l2": loss})
        print(f"Final MLP epoch{epoch}/{selection['final_epochs']}: loss={loss:.6f}", flush=True)
    model.save(out / "model.keras")
    expected = predict_scaled(x[:32], prediction_function(model, tf, len(features)), settings["batch_size"])
    reloaded = StateMLPPredictor(out).load().predict(train.iloc[:32])
    if not np.allclose(expected, reloaded, rtol=0, atol=1e-6):
        raise ValueError("Saved tuned MLP differs from its training-only reload probe")
    prediction_rows(train, all_oof[selection["selected_candidate"]]).to_parquet(out / "validation_predictions.parquet", index=False)
    write_json(out / "training_history.json", {"final": final_history})
    algorithm = "MLP-" + "-".join(map(str, candidate["widths"]))
    complete = finish_training(context, "mlp", selection, algorithm,
        {"elapsed_seconds": time.monotonic() - started, "folds": 5, "candidate_count": len(results),
         "model_count": len(results) * 5 + 1, "parameters": model.count_params(),
         "reload_training_probe_max_absolute_difference": float(np.max(np.abs(expected - reloaded))),
         "final_epochs": selection["final_epochs"], "test_used_for_selection": False, "monitoring_inference_performed": False})
    print({"selected_candidate": selection["selected_candidate"], "parameters": selection["selected_parameters"],
        "oof_accuracy": selection["validation"]["accuracy"], "training": complete["training"]}, flush=True)


if __name__ == "__main__":
    main()
