"""Independently audit current-player Deep Sets data and saved predictions.

This script never trains a model or refits preprocessing. Numeric statistics,
vocabularies, masks and transformed inputs are reconstructed independently of
the builder/predictor implementation. Existing artifacts are read only.
"""

import gc
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from tactical_features import TACTICAL_FEATURES
from tuning_common import write_json
from verify_hgb import Audit, METADATA, read, scores, sha, weights

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/position_dataset_70/deep_sets"
OUT = DATA / "experiment"
KEYS = ["demo_sha256", "round", "tick"]
NUMERIC = ["world_x", "world_y", "world_z", "hp", "armor", "helmet",
           "equipment_value", "defuse_kit", "inventory_known", "rifles", "smgs",
           "awps", "other_snipers", "shotguns", "machineguns", "pistols", "tasers",
           "weapon_unknown", "fire_grenades", "smoke_grenades", "he_grenades",
           "flashbangs", "decoy_grenades"]
CATEGORIES = ["primary_weapon", "secondary_weapon"]
BASELINES = {"hgb": ROOT / "data/position_dataset_70/tactical/hgb",
             "lr": ROOT / "data/position_dataset_70/tactical/tuning/classic"}


def frozen_files(audit, prefix, manifest, base=ROOT):
    for relative, expected in manifest.items():
        audit.check(prefix + relative, sha(base / relative) == expected)


def metric_check(audit, label, frame, probability, reported):
    computed = scores(frame, probability)
    # The existing common trainer does not include an explicit states count.
    # sklearn preserves float32 reductions for the neural trainer, whereas this
    # independent verifier intentionally computes continuous scores in float64.
    # Permit only float32 rounding, while class decisions/counts remain exact.
    continuous = {"brier", "round_weighted_brier", "log_loss", "roc_auc"}
    audit.metric_values(label, {key: value for key, value in computed.items()
                               if key in reported and key not in continuous}, reported)
    for key in continuous:
        if key in reported:
            audit.check(label + "_float32_rounding_" + key,
                        computed[key] is None and reported[key] is None
                        or computed[key] is not None and reported[key] is not None
                        and abs(computed[key] - reported[key]) <= 1e-7)
    for name in ["accuracy", "brier", "round_weighted_accuracy", "round_weighted_brier",
                 "log_loss", "roc_auc", "confusion_matrix", "classification_report"]:
        audit.check(label + "_contains_" + name, name in reported)
    return computed


def raw_checks(audit):
    source = ROOT / "data/position_dataset_70"
    states = pd.read_parquet(source / "tactical/position_states.parquet")
    players = pd.read_parquet(source / "equipment/player_equipment.parquet")
    manifest = read(DATA / "feature_manifest.json")
    audit.check("raw_source_manifest_fields", manifest["global_features"] == list(TACTICAL_FEATURES)
                and manifest["numeric_features"] == NUMERIC and manifest["categorical_features"] == CATEGORIES)
    frozen_files(audit, "raw_source_", {manifest["input_paths"][key]: expected
                                     for key, expected in manifest["input_hashes"].items()})
    audit.check("raw_archive_hash", sha(DATA / "player_data.npz") == manifest["player_data_sha256"])
    audit.check("raw_metadata_hash", sha(DATA / "metadata.parquet") == manifest["metadata_sha256"])
    audit.rows("raw_metadata_all29090_unchanged", pd.read_parquet(DATA / "metadata.parquet"), states)
    with np.load(DATA / "player_data.npz", allow_pickle=False) as file:
        raw = {name: file[name].copy() for name in file.files}
    audit.check("raw_keys_no_labels_names_ids", set(raw) == {"player_numeric", "alive", "side", "state", *CATEGORIES})
    audit.check("exact_population_and_unique_current_keys", len(states) == 29090 and len(players) == 290900
                and not states.duplicated(KEYS).any() and not players.duplicated(KEYS + ["steamid"]).any())
    groups = players.groupby(KEYS, sort=False).indices
    expected_order = []
    for key in states[KEYS].itertuples(index=False, name=None):
        indices = groups[key]
        if len(indices) != 10:
            raise ValueError("A current snapshot does not contain ten roster rows")
        expected_order.extend(indices)
    audit.check("no_extra_or_missing_player_keys", len(groups) == len(states)
                and len(expected_order) == len(set(expected_order)) == len(players))
    arranged = players.iloc[expected_order]
    expected_side = np.where(arranged.side.eq("CT"), 0, 1).astype(np.int8).reshape(-1, 10)
    expected_numeric = arranged[NUMERIC].to_numpy(np.float32).reshape(-1, 10, len(NUMERIC))
    expected_alive = expected_numeric[:, :, NUMERIC.index("hp")] > 0
    expected_numeric[~expected_alive] = 0
    audit.check("raw_side_exact_original5CT5T", set(arranged.side) == {"CT", "T"}
                and np.array_equal(raw["side"], expected_side)
                and np.all((expected_side == 0).sum(1) == 5))
    audit.check("raw_live_mask_exact_HP", raw["alive"].dtype == bool
                and np.array_equal(raw["alive"], expected_alive))
    for i, field in enumerate(NUMERIC):
        audit.check("raw_current_player_" + field,
                    np.array_equal(raw["player_numeric"][:, :, i], expected_numeric[:, :, i]))
    for field in CATEGORIES:
        expected = arranged[field].fillna("").astype(str).to_numpy(dtype=str).reshape(-1, 10)
        expected[~expected_alive] = ""
        audit.check("raw_current_weapon_" + field, np.array_equal(raw[field], expected))
    audit.check("raw136_global_features_exact_float32", np.array_equal(raw["state"],
                states[list(TACTICAL_FEATURES)].to_numpy(np.float32)))
    audit.check("raw_shapes_and_no_object_arrays", raw["player_numeric"].shape == (29090, 10, 23)
                and raw["state"].shape == (29090, 136) and all(not array.dtype.hasobject for array in raw.values()))
    for label, value in [("ct", 0), ("t", 1)]:
        audit.check(label + "_alive_counts_match_original", np.array_equal(
            (expected_alive & (expected_side == value)).sum(1), states[label + "_alive"]))
    audit.check("raw_finite_living_values", np.isfinite(expected_numeric[expected_alive]).all()
                and np.isfinite(raw["state"]).all())
    audit.check("dead_players_zero_numeric", np.all(raw["player_numeric"][~expected_alive] == 0))
    audit.check("split_membership_no_demo_leakage", states.groupby("demo_sha256").split.nunique().eq(1).all()
                and arranged.split.to_numpy().reshape(-1, 10).tolist() == [[role] * 10 for role in states.split])
    for role, count, demos in [("train", 22808, 56), ("test", 3948, 9), ("holdout", 2334, 5)]:
        frame = states[states.split.eq(role)]
        audit.check("population_" + role, len(frame) == count and frame.demo_sha256.nunique() == demos)
    return states, raw


def preprocessing_checks(audit, prefix, folder, raw, fit_indices):
    schema = read(folder / "feature_schema.json")
    with np.load(folder / "preprocessing.npz", allow_pickle=False) as file:
        arrays = {name: file[name].copy() for name in file.files}
    live = raw["alive"][fit_indices]
    audit.check(prefix + "_schema_no_identity_or_target", schema["numeric_features"] == NUMERIC
                and schema["state_features"] == list(TACTICAL_FEATURES)
                and set(schema["vocabularies"]) == set(CATEGORIES)
                and schema["unknown_category_index"] == 0)
    audit.check(prefix + "_fit_population", schema["fit_states"] == len(fit_indices)
                and schema["fit_live_player_rows"] == int(live.sum()))
    audit.check(prefix + "_four_scaler_arrays_only", set(arrays) == {
        "player_mean", "player_scale", "state_mean", "state_scale"})
    for kind, values in [("player", raw["player_numeric"][fit_indices][live]),
                         ("state", raw["state"][fit_indices])]:
        mean = np.mean(values, axis=0, dtype=np.float64).astype(np.float32)
        scale = np.std(values, axis=0, dtype=np.float64, ddof=0).astype(np.float32)
        scale[scale < 1e-6] = 1.
        audit.check(prefix + "_" + kind + "_mean_fit_only", np.array_equal(mean, arrays[kind + "_mean"]))
        audit.check(prefix + "_" + kind + "_scale_fit_only", np.array_equal(scale, arrays[kind + "_scale"]))
    for field in CATEGORIES:
        expected = sorted(set(raw[field][fit_indices][live].tolist()))
        audit.check(prefix + "_" + field + "_vocabulary_live_fit_only", schema["vocabularies"][field] == expected)
    audit.check(prefix + "_player_width", schema["player_width"] == 23
                + sum(len(values) + 1 for values in schema["vocabularies"].values()))
    return schema, arrays


def independent_inputs(raw, indices, schema, arrays):
    numeric = raw["player_numeric"][indices]
    live, side = raw["alive"][indices], raw["side"][indices]
    scaled = (np.where(live[..., None], numeric, 0) - arrays["player_mean"]) / arrays["player_scale"]
    width = schema["player_width"]
    values = np.zeros((*live.shape, width), dtype=np.float32)
    values[:, :, :23] = scaled
    offset = 23
    for field in CATEGORIES:
        vocab = schema["vocabularies"][field]
        original = raw[field][indices]
        known = np.zeros(live.shape, dtype=bool)
        for i, name in enumerate(vocab, 1):
            matching = original == name
            values[:, :, offset + i] = matching
            known |= matching
        values[:, :, offset] = ~known
        offset += len(vocab) + 1
    values[~live] = 0
    return {"players": values, "ct_mask": (live & (side == 0))[..., None].astype(np.float32),
            "t_mask": (live & (side == 1))[..., None].astype(np.float32),
            "state": ((raw["state"][indices] - arrays["state_mean"]) / arrays["state_scale"]).astype(np.float32)}


def infer(model, inputs, batch=256):
    result = []
    for start in range(0, len(inputs["state"]), batch):
        part = {key: value[start:start + batch] for key, value in inputs.items()}
        result.append(model(part, training=False).numpy()[:, 0])
    return np.concatenate(result)


def architecture_checks(audit, prefix, model, schema, config, tf):
    shapes = {item.name.split(":")[0]: tuple(item.shape[1:]) for item in model.inputs}
    audit.check(prefix + "_input_output_contract", shapes == {
        "players": (10, schema["player_width"]), "ct_mask": (10, 1), "t_mask": (10, 1), "state": (136,)}
        and tuple(model.output_shape) == (None, 1))
    expected_dense = {"shared_player_1": config["player_widths"][0],
                      "shared_player_2": config["player_widths"][1],
                      "global_state": config["global_width"], "combined_hidden": config["head_width"],
                      "ct_probability": 1}
    dense = {layer.name: layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)}
    audit.check(prefix + "_shared_small_dense_architecture", set(dense) == set(expected_dense)
                and all(dense[name].units == size for name, size in expected_dense.items()))
    for name, layer in dense.items():
        activation = "sigmoid" if name == "ct_probability" else "relu"
        audit.check(prefix + "_activation_" + name, layer.activation.__name__ == activation)
        if name != "ct_probability":
            audit.check(prefix + "_regularizer_" + name,
                        np.isclose(float(layer.kernel_regularizer.l2), config["l2"], atol=1e-12))
    audit.check(prefix + "_no_lambda_custom_layers", not any(isinstance(layer, tf.keras.layers.Lambda) for layer in model.layers))
    audit.check(prefix + "_dropout", model.get_layer("head_dropout").rate == config["dropout"])
    for side in ["ct", "t"]:
        audit.check(prefix + "_" + side + "_mask_and_sum", isinstance(model.get_layer(side + "_alive_mask"), tf.keras.layers.Multiply)
            and isinstance(model.get_layer(side + "_roster_mean"), tf.keras.layers.GlobalAveragePooling1D)
            and model.get_layer(side + "_sum").scale == 10
            and model.get_layer(side + "_sum").offset == 0)


def invariant_checks(audit, prefix, model, inputs):
    count = min(128, len(inputs["state"]))
    subset = {key: value[:count].copy() for key, value in inputs.items()}
    expected = infer(model, subset)
    permutation = np.random.default_rng(20261206).permutation(10)
    changed = {key: value.copy() for key, value in subset.items()}
    for key in ["players", "ct_mask", "t_mask"]:
        changed[key] = changed[key][:, permutation]
    audit.check(prefix + "_player_permutation_invariance", np.allclose(expected, infer(model, changed), atol=2e-6, rtol=0))
    changed = {key: value.copy() for key, value in subset.items()}
    dead = (changed["ct_mask"] + changed["t_mask"])[..., 0] == 0
    changed["players"][dead] = 1234.
    audit.check(prefix + "_dead_embeddings_cannot_change_prediction", np.allclose(expected, infer(model, changed), atol=2e-6, rtol=0))


def prediction_check(audit, prefix, path, model, inputs, frame, local_indices):
    saved = pd.read_parquet(path)
    audit.rows(prefix + "_exact_ordered_metadata", saved, frame)
    audit.check(prefix + "_exact_indices_and_unique_rows", np.array_equal(saved.row_index, local_indices)
                and not saved.duplicated(KEYS).any())
    audit.probabilities(prefix + "_valid_saved_probability", saved.ct_probability, len(frame))
    actual = infer(model, inputs)
    audit.check(prefix + "_independent_input_model_prediction", np.allclose(actual, saved.ct_probability, atol=2e-6, rtol=0))
    # Metrics are recomputed from the exact serialized probability vector so a
    # float32 inference rounding difference cannot alter the audit's threshold.
    return saved.ct_probability.to_numpy(), actual


def epoch_checks(audit, prefix, history, settings, inner):
    rows = history["epochs"]
    audit.check(prefix + "_consecutive_finite_epochs", [row["epoch"] for row in rows] == list(range(1, len(rows) + 1))
                and all(np.isfinite(row["weighted_training_loss_with_l2"]) for row in rows)
                and history["epochs_trained"] == len(rows))
    if not inner:
        audit.check(prefix + "_no_outer_validation_stopping", history["validation_used_for_stopping"] is False
                    and history["selected_epochs"] == history["fixed_epochs"] == len(rows)
                    and all(set(row) == {"epoch", "weighted_training_loss_with_l2"} for row in rows))
        return history["selected_epochs"]
    best_epoch, accuracy, brier, stale, stopped_at = 0, -1., float("inf"), 0, None
    for row in rows:
        a, b = row["validation_accuracy"], row["validation_round_weighted_brier"]
        audit.check(prefix + "_finite_inner_metrics_" + str(row["epoch"]), 0 <= a <= 1 and 0 <= b <= 1)
        better = a > accuracy + 1e-12 or abs(a - accuracy) <= 1e-12 and b < brier - 1e-6
        if better:
            best_epoch, accuracy, brier, stale = row["epoch"], a, b, 0
        else:
            stale += 1
        if stale >= settings["patience"] and stopped_at is None:
            stopped_at = row["epoch"]
    audit.check(prefix + "_inner_best_epoch_reconstructed", best_epoch == history["selected_epochs"]
                and history["fixed_epochs"] is None and history["validation_used_for_stopping"] is True)
    audit.check(prefix + "_inner_patience_or_cap", len(rows) <= settings["max_epochs"]
                and (stopped_at == len(rows) or stopped_at is None and len(rows) == settings["max_epochs"]))
    audit.check(prefix + "_saved_inner_best_metrics", abs(history["validation"]["accuracy"] - accuracy) < 1e-12
                and abs(history["validation"]["round_weighted_brier"] - brier) < 1e-12)
    return best_epoch


def baseline_fold_checks(audit, plan, train, splits):
    collected = {}
    for key, directory in BASELINES.items():
        selected = read(directory / "selection.json")["selected_candidate"]
        audit.check(key + "_same_historical_selected_candidate", selected == plan["baseline_selections"][key])
        pooled = pd.read_parquet(directory / "validation_predictions.parquet")
        audit.rows(key + "_pooled_OOF_exact_order", pooled, train)
        audit.check(key + "_pooled_indices", np.array_equal(pooled.row_index, np.arange(len(train))))
        audit.probabilities(key + "_pooled_valid_probability", pooled.ct_probability, len(train))
        coverage = np.zeros(len(train), dtype=int)
        for fold, (fit, val) in enumerate(splits, 1):
            folder = directory / "candidates" / selected / f"fold_{fold}"
            saved = pd.read_parquet(folder / "validation_predictions.parquet")
            history = read(folder / "history.json")
            prefix = f"{key}_same_fold{fold}"
            audit.rows(prefix + "_metadata", saved, train.iloc[val])
            audit.check(prefix + "_exact_rows_and_demos", np.array_equal(saved.row_index, val)
                        and history["train_demos"] == sorted(train.iloc[fit].demo_filename.unique())
                        and history["validation_demos"] == sorted(train.iloc[val].demo_filename.unique()))
            audit.check(prefix + "_same_original_file", plan["folds"][fold - 1]["baseline_folders"][key]
                        == folder.relative_to(ROOT).as_posix())
            audit.check(prefix + "_pooled_placement", np.array_equal(saved.ct_probability, pooled.ct_probability.to_numpy()[val]))
            coverage[val] += 1
        audit.check(key + "_all_rows_once_OOF", np.all(coverage == 1))
        collected[key] = pooled.ct_probability.to_numpy()
    return collected


def audit_cv(audit, plan, selection, train, raw_train, tf):
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
        train[list(TACTICAL_FEATURES)], train.ct_win, train.demo_filename))
    collected = baseline_fold_checks(audit, plan, train, splits)
    pooled = pd.read_parquet(OUT / "validation_predictions.parquet")
    audit.rows("deep_sets_pooled_OOF_order", pooled, train)
    audit.check("deep_sets_pooled_OOF_indices", np.array_equal(pooled.row_index, np.arange(len(train)))
                and not pooled.duplicated(KEYS).any())
    audit.probabilities("deep_sets_pooled_OOF_probability", pooled.ct_probability, len(train))
    coverage, epochs = np.zeros(len(train), dtype=int), []
    for fold, ((fit, val), spec) in enumerate(zip(splits, plan["folds"]), 1):
        audit.check(f"fold{fold}_outer_frozen_group_split", spec["fold"] == fold
                    and spec["fit_row_indices"] == fit.tolist() and spec["validation_row_indices"] == val.tolist()
                    and spec["train_demos"] == sorted(train.iloc[fit].demo_filename.unique())
                    and spec["validation_demos"] == sorted(train.iloc[val].demo_filename.unique())
                    and not set(spec["train_demos"]) & set(spec["validation_demos"]))
        splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=4200 + fold)
        a, b = next(splitter.split(np.zeros(len(fit)), groups=train.iloc[fit].demo_filename))
        inner_fit, inner_val = fit[a], fit[b]
        audit.check(f"fold{fold}_inner_split_reconstructed", spec["inner_fit_row_indices"] == inner_fit.tolist()
                    and spec["inner_validation_row_indices"] == inner_val.tolist()
                    and spec["inner_train_demos"] == sorted(train.iloc[inner_fit].demo_filename.unique())
                    and spec["inner_validation_demos"] == sorted(train.iloc[inner_val].demo_filename.unique()))
        audit.check(f"fold{fold}_inner_outer_no_leakage", not set(spec["inner_train_demos"]) & set(spec["inner_validation_demos"])
                    and set(inner_fit) | set(inner_val) == set(fit)
                    and not (set(inner_fit) | set(inner_val)) & set(val))
        selected_epoch = None
        for kind, fitting, validating, folder in [
                ("inner", inner_fit, inner_val, OUT / f"fold_{fold}/inner"),
                ("outer", fit, val, OUT / f"fold_{fold}")]:
            prefix = f"fold{fold}_{kind}"
            history = read(folder / "history.json")
            audit.check(prefix + "_training_history_contract", history["plan_sha256"] == sha(OUT / "plan.json")
                        and history["fit_row_indices"] == fitting.tolist()
                        and history["validation_row_indices"] == validating.tolist()
                        and history["train_demos"] == sorted(train.iloc[fitting].demo_filename.unique())
                        and history["validation_demos"] == sorted(train.iloc[validating].demo_filename.unique())
                        and history["seed"] == 42 + fold)
            frozen_files(audit, prefix + "_checkpoint_", history["artifacts"], folder)
            current_epoch = epoch_checks(audit, prefix, history, plan["settings"], kind == "inner")
            if kind == "inner":
                selected_epoch = current_epoch
            else:
                audit.check(prefix + "_refit_uses_only_inner_selected_epochs", current_epoch == selected_epoch)
                audit.check(prefix + "_selection_fold_record", selection["folds"][fold - 1] == history)
                epochs.append(current_epoch)
            schema, arrays = preprocessing_checks(audit, prefix, folder, raw_train, fitting)
            model = tf.keras.models.load_model(folder / "model.keras", compile=False)
            architecture_checks(audit, prefix, model, schema, plan["config"], tf)
            audit.check(prefix + "_actual_parameter_and_width_counts", history["parameter_count"] == model.count_params()
                        and history["player_input_width"] == schema["player_width"])
            for role, indices in [("train", fitting), ("validation", validating)]:
                inputs = independent_inputs(raw_train, indices, schema, arrays)
                probability, _ = prediction_check(audit, prefix + "_" + role, folder / (role + "_predictions.parquet"),
                    model, inputs, train.iloc[indices], indices)
                metric_check(audit, prefix + "_" + role + "_metrics", train.iloc[indices], probability, history[role])
                if role == "validation":
                    invariant_checks(audit, prefix, model, inputs)
                    if kind == "outer":
                        audit.check(prefix + "_pooled_OOF_placement", np.array_equal(probability, pooled.ct_probability.to_numpy()[val]))
            del model
            tf.keras.backend.clear_session()
            gc.collect()
        coverage[val] += 1
    audit.check("deep_sets_OOF_all_rows_once", np.all(coverage == 1))
    audit.check("final_epochs_median_inner_choices", selection["final_epochs"] == int(np.median(epochs)))
    collected["deep_sets"] = pooled.ct_probability.to_numpy()
    computed = {}
    for key, probability in collected.items():
        computed[key] = metric_check(audit, key + "_OOF_selection_metrics", train, probability, selection["oof_models"][key])
    best_accuracy = max(item["accuracy"] for item in computed.values())
    eligible = [name for name in plan["variant_order"] if best_accuracy - computed[name]["accuracy"] <= 1e-12]
    chosen = min(eligible, key=lambda name: (computed[name]["round_weighted_brier"], plan["variant_order"].index(name)))
    audit.check("selection_independent_OOF_only", chosen == selection["selected_variant"]
                and selection["monitoring_used_for_selection"] is False
                and selection["epoch_selection_uses_outer_oof"] is False)
    return collected, epochs


def phase_checks(audit, prefix, frame, probability, reported):
    pre = frame.bomb_planted.eq(0).to_numpy()
    five = (frame.ct_alive.eq(5) & frame.t_alive.eq(5)).to_numpy()
    masks = {"five_v_five_preplant": pre & five, "losses_preplant": pre & ~five, "postplant": ~pre}
    audit.check(prefix + "_phases_cover_all_states", set(reported) == set(masks)
                and np.all(sum(mask.astype(int) for mask in masks.values()) == 1))
    for name, mask in masks.items():
        metric_check(audit, prefix + "_" + name, frame.loc[mask], probability[mask], reported[name])


def final_checks(audit, plan, selection, comparison, states, raw, collected, tf):
    folder = OUT / "deep_sets"
    training = read(folder / "training.json")
    train_indices = np.flatnonzero(states.split.eq("train").to_numpy())
    train = states.iloc[train_indices].reset_index(drop=True)
    audit.check("final_fit_only56_training_demos", training["train_demos"] == sorted(train.demo_filename.unique())
                and training["seed"] == 42 and training["fixed_epochs"] == selection["final_epochs"]
                and training["plan_sha256"] == sha(OUT / "plan.json"))
    epoch_checks(audit, "final_fit", training, plan["settings"], False)
    frozen_files(audit, "final_model_", training["artifacts"], folder)
    schema, arrays = preprocessing_checks(audit, "final", folder, raw, train_indices)
    model = tf.keras.models.load_model(folder / "model.keras", compile=False)
    architecture_checks(audit, "final", model, schema, plan["config"], tf)
    audit.check("final_model_actual_parameters", training["parameter_count"] == model.count_params()
                == comparison["training"]["parameter_count"] and training["player_input_width"] == schema["player_width"])
    final_report = read(folder / "position_model_metrics.json")
    for section, split, filename in [("train_models", "train", "train_predictions.parquet"),
                                     ("oof_models", "train", "validation_predictions.parquet"),
                                     ("monitoring9_models", "test", "test_predictions.parquet"),
                                     ("models", "holdout", "reused5_predictions.parquet")]:
        indices = np.flatnonzero(states.split.eq(split).to_numpy())
        frame = states.iloc[indices].reset_index(drop=True)
        for key in plan["variant_order"]:
            prefix = section + "_" + key
            if section == "oof_models":
                probability = collected[key]
            elif key == "deep_sets":
                inputs = independent_inputs(raw, indices, schema, arrays)
                probability, _ = prediction_check(audit, prefix, folder / filename, model, inputs, frame, np.arange(len(frame)))
                if split == "test":
                    invariant_checks(audit, "final", model, inputs)
            else:
                directory = OUT / "baselines" / key if split == "train" else BASELINES[key]
                saved = pd.read_parquet(directory / filename)
                audit.rows(prefix + "_metadata", saved, frame)
                audit.check(prefix + "_unique_full_population", len(saved) == len(frame) and not saved.duplicated(KEYS).any())
                bundle = joblib.load(BASELINES[key] / "position_model.joblib")
                audit.check(prefix + "_original136_features", bundle["features"] == list(TACTICAL_FEATURES))
                actual = bundle["model"].predict_proba(frame[list(TACTICAL_FEATURES)])[:, list(bundle["model"].classes_).index(1)]
                audit.check(prefix + "_original_model_parity", np.allclose(actual, saved.ct_probability, atol=1e-14, rtol=0))
                probability = saved.ct_probability.to_numpy()
                del bundle
            metric_check(audit, prefix + "_metrics", frame, probability, comparison[section][key])
            phase_checks(audit, prefix, frame, probability, comparison["phase_metrics"][section][key])
            if key == "deep_sets":
                reported = {"train_models": final_report["models"]["С позициями"]["training_metrics"],
                            "oof_models": final_report["models"]["С позициями"]["validation"],
                            "monitoring9_models": final_report["models"]["С позициями"],
                            "models": final_report["reused5_metrics"]}[section]
                metric_check(audit, "standard_model_report_" + section, frame, probability, reported)
    strongest = max(["hgb", "lr"], key=lambda name: comparison["oof_models"][name]["accuracy"])
    gain = 100 * (comparison["oof_models"]["deep_sets"]["accuracy"] - comparison["oof_models"][strongest]["accuracy"])
    positive = 0
    for spec, delta in zip(plan["folds"], comparison["fold_deltas"]):
        val = np.asarray(spec["validation_row_indices"])
        results = {name: scores(train.iloc[val], collected[name][val]) for name in plan["variant_order"]}
        difference = 100 * (results["deep_sets"]["accuracy"] - results[strongest]["accuracy"])
        positive += difference > 0
        audit.check("fold_delta_" + str(spec["fold"]), delta["fold"] == spec["fold"]
                    and abs(difference - delta["accuracy_delta_pp"]) < 1e-12
                    and abs(results["deep_sets"]["brier"] - results[strongest]["brier"] - delta["brier_delta"]) < 1e-12)
    brier_ok = all(comparison["oof_models"]["deep_sets"][metric] <= comparison["oof_models"][strongest][metric]
                   for metric in ["brier", "round_weighted_brier"])
    continuation = comparison["continuation"]
    audit.check("preregistered_continuation_criterion_exact", continuation["best_baseline"] == strongest
                and abs(continuation["accuracy_gain_pp"] - gain) < 1e-12 and continuation["positive_folds"] == positive
                and continuation["brier_no_worse"] == brier_ok
                and continuation["passed"] == (gain >= 1 and positive >= 3 and brier_ok))
    del model
    tf.keras.backend.clear_session()


def history_checks(audit):
    preserved = read(OUT / "baseline_preservation.json")
    archived = read(ROOT / "data/history/before_deep_sets/experiment_history.json")
    current = read(ROOT / "experiment_history.json")
    audit.check("twenty_one_prior_runs_archived", preserved["prior_history_runs"] == len(archived["runs"]) == 21)
    audit.check("all_previous_history_records_exact", current["runs"][:21] == archived["runs"])
    audit.check("one_new_run_only_twenty_two_unique", len(current["runs"]) == len({item["id"] for item in current["runs"]}) == 22)
    source = OUT / "deep_sets/position_model_metrics.json"
    added = current["runs"][-1]
    audit.check("history_new_deep_sets_actual_report", added["source_file"] == source.relative_to(ROOT).as_posix()
                and added["source_sha256"] == sha(source) and added["feature_set"] == "deep_sets"
                and added["algorithm"] == "Deep Sets")
    metrics = read(source)["models"]["С позициями"]
    audit.check("history_actual_metrics", added["accuracy"] == metrics["accuracy"] and added["brier"] == metrics["brier"])
    frozen_files(audit, "old_preserved_", preserved["artifacts"])
    return len(preserved["artifacts"])


def verify():
    audit, result = Audit(), {"passed": False, "experiment": "deep_sets"}
    try:
        if not (OUT / "comparison.json").exists() or len(read(ROOT / "experiment_history.json")["runs"]) != 22:
            raise ValueError("Wait for final evaluation and the twenty-second history record")
        plan, selection, complete, comparison = [read(OUT / name) for name in
                                                ["plan.json", "selection.json", "training_complete.json", "comparison.json"]]
        plan_sha = sha(OUT / "plan.json")
        result.update(plan_sha256=plan_sha, comparison_sha256=sha(OUT / "comparison.json"),
                      training_manifest_sha256=sha(OUT / "training_complete.json"), verifier_sha256=sha(Path(__file__)))
        audit.check("same_frozen_plan", all(record["plan_sha256"] == plan_sha for record in [selection, complete, comparison]))
        frozen_files(audit, "input_", plan["inputs"])
        frozen_files(audit, "completed_training_", complete["artifacts"])
        audit.check("fixed_small_architecture", plan["config"] == comparison["config"] == {
            "player_widths": [32, 32], "global_width": 32, "head_width": 32, "dropout": .1, "l2": .0001})
        audit.check("fixed_training_budget", plan["budget"] == {
            "inner_selection_fits": 5, "outer_refits": 5, "final_fits": 1, "total_new_fits": 11}
            and complete["training"]["new_fits"] == 11 and len(list(OUT.rglob("model.keras"))) == 11)
        audit.check("fixed_settings", plan["settings"] == {
            "learning_rate": .001, "batch_size": 256, "max_epochs": 40, "patience": 7,
            "inner_validation_fraction": .2, "inner_split_seed_offset": 4200, "seed": 42, "threads": 4})
        audit.check("all_states_fixed_threshold_no_new_parameter_search", plan["threshold"] == comparison["threshold"] == .5
                    and plan["all_original_states_kept"] is True and comparison["all_original_states_kept"] is True
                    and plan["parameter_search"] is False and comparison["parameter_search"] is False)
        audit.check("controls_not_used_for_training_or_selection", plan["monitoring_used_for_selection"] is False
                    and complete["monitoring_inference_performed"] is False and comparison["monitoring_used_for_selection"] is False
                    and plan["fresh_holdout"] is False and comparison["fresh_holdout"] is False
                    and comparison["baseline_predictions_reused"] is True)
        audit.check("same_three_models_and_selected_version", plan["variant_order"] == comparison["variant_order"] == ["hgb", "lr", "deep_sets"]
                    and selection["selected_variant"] == comparison["selected_variant"])
        states, raw = raw_checks(audit)
        train_indices = np.flatnonzero(states.split.eq("train").to_numpy())
        train = states.iloc[train_indices].reset_index(drop=True)
        raw_train = {name: value[train_indices] for name, value in raw.items()}
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        tf.config.threading.set_inter_op_parallelism_threads(2)
        tf.config.threading.set_intra_op_parallelism_threads(4)
        collected, epochs = audit_cv(audit, plan, selection, train, raw_train, tf)
        audit.check("completed_final_epochs_and_fold_epochs", complete["training"]["fold_epochs"] == epochs
                    and complete["training"]["final_epochs"] == selection["final_epochs"]
                    and comparison["training"] == complete["training"])
        final_checks(audit, plan, selection, comparison, states, raw, collected, tf)
        preserved = history_checks(audit)
        frozen_files(audit, "input_still_frozen_", plan["inputs"])
        audit.check("plan_still_frozen", sha(OUT / "plan.json") == plan_sha)
        result.update(passed=True, old_artifacts_verified=preserved, classifier_fits_during_audit=0,
                      raw_states_reconstructed=len(states), raw_player_records_reconstructed=len(states) * 10,
                      saved_neural_models_verified=11, baseline_folds_verified=10,
                      selected_variant=selection["selected_variant"], final_epochs=selection["final_epochs"],
                      continuation_passed=comparison["continuation"]["passed"])
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result.update(checks=len(audit.checks), conditions=audit.checks)
        write_json(OUT / "verification.json", result)
    print({key: value for key, value in result.items() if key != "conditions"}, flush=True)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        verify()
