"""Independent audit of HGB learning subsets and added height features.

Only reads saved checkpoints and recomputes predictions/metrics. Never fits a
classifier or modifies earlier experiment artifacts.
"""

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from tactical_features import TACTICAL_FEATURES
from tuning_common import write_json
from verify_hgb import Audit, METADATA, expected_binner, read, scores, sha, weights

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/position_dataset_70/height"
OUT = DATA / "hgb_experiment"
OLD = ROOT / "data/position_dataset_70/tactical/hgb"
SEEDS = [42, 137, 2026]
FRACTIONS = [.25, .5, .75]


def choose(results, order):
    accuracy = max(results[name]["accuracy"] for name in order)
    eligible = [name for name in order if accuracy - results[name]["accuracy"] <= 1e-12]
    return min(eligible, key=lambda name: (results[name]["round_weighted_brier"], order.index(name)))


def probability_check(audit, name, actual, saved):
    p, expected = np.asarray(actual), np.asarray(saved)
    audit.probabilities(name + "_valid", expected, len(p))
    audit.check(name + "_checkpoint_predictions", np.allclose(p, expected, atol=1e-14, rtol=0))


def model_checks(audit, name, model, parameters, fitting, features):
    actual = model.get_params(deep=False)
    audit.check(name + "_native_numeric_HGB_without_scaler", type(model) is HistGradientBoostingClassifier
        and getattr(model, "_preprocessor", None) is None)
    audit.check(name + "_same_original_parameters", all(actual[key] == value for key, value in parameters.items()))
    audit.check(name + "_200_iterations_no_internal_validation", actual["early_stopping"] is False
        and not model.do_early_stopping_ and model.n_iter_ == actual["max_iter"] == 200
        and actual["random_state"] == 42 and actual["max_bins"] == 255)
    audit.check(name + "_feature_order_classes", list(model.feature_names_in_) == features
        and model.n_features_in_ == len(features) and np.array_equal(model.classes_, [0, 1]))
    native, expected = model._bin_mapper, expected_binner(fitting, features)
    audit.check(name + "_native_bins_fitted_only_to_selected_demos", native.n_bins == 256
        and not np.any(native.is_categorical_)
        and np.array_equal(native.n_bins_non_missing_, expected["counts"])
        and len(native.bin_thresholds_) == len(features)
        and all(np.array_equal(left, right) for left, right in zip(native.bin_thresholds_, expected["thresholds"])))
    positive = np.average(fitting.ct_win.to_numpy(float), weights=weights(fitting))
    audit.check(name + "_round_weighted_selected_training_prior", np.allclose(model._baseline_prediction,
        np.log(positive / (1 - positive)), atol=1e-12, rtol=0))


def prediction_checks(audit, name, path, model, frame, features, row_indices, require_row_index=True):
    saved = pd.read_parquet(path)
    audit.rows(name + "_metadata_alignment", saved, frame)
    audit.check(name + "_row_count_and_unique_keys", len(saved) == len(frame)
        and not saved.duplicated(["demo_sha256", "tick"]).any())
    if "row_index" in saved.columns:
        audit.check(name + "_original_row_indices", np.array_equal(saved.row_index, row_indices))
    else:
        # Original monitoring files predate row_index. Exact ordered METADATA
        # above still checks every row; all newly created files require indices.
        audit.check(name + "_legacy_metadata_order_without_row_index", not require_row_index)
    probability = model.predict_proba(frame[features])[:, 1]
    probability_check(audit, name, probability, saved.ct_probability)
    return scores(frame, probability), probability


def expected_splits(train):
    return list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
        train[list(TACTICAL_FEATURES)], train.ct_win, train.demo_filename))


def subset_indices(train, fit, fold, seed, fraction):
    ordered = np.random.default_rng(seed + 1009 * fold).permutation(sorted(train.iloc[fit].demo_filename.unique())).tolist()
    selected = sorted(ordered[:math.ceil(len(ordered) * fraction)])
    rows = fit[train.iloc[fit].demo_filename.isin(selected).to_numpy()]
    return ordered, selected, rows


def frozen_files(audit, prefix, manifest, base=ROOT):
    for relative, expected in manifest.items():
        audit.check(prefix + relative, sha(base / relative) == expected)


def height_data_checks(audit, states, features):
    """Reconstruct all23 additions directly from raw current-player rows.

This vector-based implementation does not call height_frame_features or the
dataset builder. The all-nearest tie reduction is independently reproduced.
"""
    original = pd.read_parquet(ROOT / "data/position_dataset_70/tactical/position_states.parquet")
    pd.testing.assert_frame_equal(states[original.columns], original, check_exact=True)
    audit.check("all143_original_columns_dtypes_order_unchanged", len(original.columns) == 143)
    fields = ["mean_z", "min_z", "max_z", "std_z", "range_z",
        "nearest_enemy_signed_dz_mean", "nearest_enemy_abs_dz_mean", "nearest_enemy_available",
        "nearest_ally_signed_dz_mean", "nearest_ally_abs_dz_mean", "nearest_ally_available"]
    added = [f"height_{side}_{field}" for side in ["ct", "t"] for field in fields] + ["height_ct_minus_t_mean_z"]
    audit.check("exact136_plus23_height_features", features["baseline"] == list(TACTICAL_FEATURES)
        and len(features["baseline"]) == 136 and features["height"] == features["baseline"] + added
        and len(set(features["height"])) == 159 and not set(METADATA).intersection(features["height"]))
    manifest = read(DATA / "feature_manifest.json")
    audit.check("height_dataset_manifest_hash_and_schema", manifest["states_sha256"] == sha(DATA / "position_states.parquet")
        and manifest["features"] == features["height"] and manifest["feature_sets"] == features
        and manifest["new_features"] == {"height": added})
    frozen_files(audit, "height_source_", {manifest["input_paths"][key]: value
        for key, value in manifest["input_hashes"].items()})
    players = pd.read_parquet(ROOT / manifest["input_paths"]["player_equipment"])
    keys = ["demo_sha256", "round", "tick"]
    audit.check("unique_current_state_and_player_keys", not states.duplicated(keys).any()
        and not players.duplicated(keys + ["steamid"]).any())
    groups = players.groupby(keys, sort=False).indices
    mapping = {key: number for number, key in enumerate(states[keys].itertuples(index=False, name=None))}
    audit.check("same_current_ticks_with_ten_players", len(states) == 29090 and len(players) == 290900
        and set(groups) == set(mapping) and all(len(indices) == 10 for indices in groups.values()))
    split_by_demo = states.groupby("demo_sha256").split.first()
    audit.check("player_state_roles_match", players.split.eq(players.demo_sha256.map(split_by_demo)).all())
    hp = players.hp.to_numpy(float)
    audit.check("valid_source_health_and_sides", np.isfinite(hp).all() and ((hp >= 0) & (hp <= 100)).all()
        and set(players.side) == {"CT", "T"})
    xyz = players[["world_x", "world_y", "world_z"]].to_numpy(float)
    side = players.side.to_numpy()
    audit.check("finite_current_living_coordinates", np.isfinite(xyz[hp > 0]).all())
    expected = np.zeros((len(states), len(added)), dtype=float)
    expected_alive = np.zeros((len(states), 2), dtype=int)
    for key, indices in groups.items():
        row = mapping[key]
        live = indices[hp[indices] > 0]
        coordinate, team = xyz[live], side[live]
        for team_number, label in enumerate(["CT", "T"]):
            roster = np.flatnonzero(team == label)
            enemy = np.flatnonzero(team != label)
            expected_alive[row, team_number] = len(roster)
            offset = 11 * team_number
            if not len(roster):
                continue
            z = coordinate[roster, 2]
            expected[row, offset:offset + 5] = [np.mean(z), np.min(z), np.max(z), np.std(z, ddof=0), np.ptp(z)]
            for kind_number, candidates in enumerate([enemy, roster]):
                values = []
                for player in roster:
                    neighbours = candidates[candidates != player] if kind_number else candidates
                    if not len(neighbours):
                        continue
                    distance = ((coordinate[neighbours, :2] - coordinate[player, :2]) ** 2).sum(axis=1)
                    nearest = neighbours[distance == distance.min()]
                    delta = coordinate[player, 2] - coordinate[nearest, 2]
                    values.append([np.mean(delta), np.mean(np.abs(delta))])
                at = offset + 5 + kind_number * 3
                if values:
                    expected[row, at:at + 2] = np.mean(values, axis=0)
                    expected[row, at + 2] = 1
        if expected_alive[row].min() > 0:
            expected[row, -1] = expected[row, 0] - expected[row, 11]
    audit.check("raw_alive_counts_equal_existing_state", np.array_equal(expected_alive,
        states[["ct_alive", "t_alive"]].to_numpy()))
    actual = states[added].to_numpy(float)
    audit.check("all23_features_independently_recomputed_at_same_tick", np.allclose(actual, expected, rtol=0, atol=1e-10))
    audit.check("all159_predictors_finite", np.isfinite(states[features["height"]].to_numpy(float)).all())
    return float(np.max(np.abs(actual - expected)))


def fold_plan_checks(audit, plan, train):
    splits = expected_splits(train)
    old_id = read(OLD / "selection.json")["selected_candidate"]
    audit.check("five_original_group_folds", len(plan["folds"]) == 5)
    for number, (fit, val) in enumerate(splits, 1):
        fold = plan["folds"][number - 1]
        audit.check(f"fold{number}_exact_original_indices_and_demos", fold["fold"] == number
            and fold["fit_row_indices"] == fit.tolist() and fold["validation_row_indices"] == val.tolist()
            and fold["train_demos"] == sorted(train.iloc[fit].demo_filename.unique())
            and fold["validation_demos"] == sorted(train.iloc[val].demo_filename.unique())
            and set(fold["train_demos"]).isdisjoint(fold["validation_demos"]))
        old_folder = OLD / "candidates" / old_id / f"fold_{number}"
        audit.check(f"fold{number}_source_is_original_not_regularized", (ROOT / fold["source_model_file"]).resolve()
            == (old_folder / "model.joblib").resolve())
        old_prediction = pd.read_parquet(old_folder / "validation_predictions.parquet")
        audit.rows(f"fold{number}_same_original_validation_rows", old_prediction, train.iloc[val])
        audit.check(f"fold{number}_same_original_validation_indices", np.array_equal(old_prediction.row_index, val))
        subsets = fold["curve_subsets"]
        audit.check(f"fold{number}_nine_planned_subsets", len(subsets) == 9
            and [(s["seed"], s["fraction"]) for s in subsets] == [(seed, fraction) for seed in SEEDS for fraction in FRACTIONS])
        for seed in SEEDS:
            previous = set()
            for fraction in FRACTIONS:
                subset = next(s for s in subsets if s["seed"] == seed and s["fraction"] == fraction)
                ordered, names, rows = subset_indices(train, fit, number, seed, fraction)
                label = f"fold{number}_seed{seed}_fraction{fraction}"
                audit.check(label + "_RNG_ceil_prefix_and_whole_demos", subset["ordered_train_demos"] == ordered
                    and subset["train_demos"] == names and subset["fit_row_indices"] == rows.tolist())
                audit.check(label + "_nested_disjoint_from_validation", previous < set(names)
                    and set(names).issubset(fold["train_demos"])
                    and set(names).isdisjoint(fold["validation_demos"]))
                previous = set(names)
    return splits


def checkpoint_checks(audit, folder, train, fit, val, features, plan, fold, seed=None, fraction=None, reused=False):
    name = folder.relative_to(OUT).as_posix()
    history = read(folder / "history.json")
    expected_source = ROOT / plan["folds"][fold - 1]["source_model_file"] if reused else folder / "model.joblib"
    audit.check(name + "_checkpoint_partition_contract", history["fold"] == fold
        and history["seed"] == seed and history["fraction"] == fraction and history["reused"] is reused
        and history["features"] == features and history["parameters"] == plan["parameters"]
        and history["plan_sha256"] == sha(OUT / "plan.json")
        and history["train_demos"] == sorted(train.iloc[fit].demo_filename.unique())
        and history["validation_demos"] == sorted(train.iloc[val].demo_filename.unique())
        and history["fit_rows"] == len(fit) and history["validation_rows"] == len(val)
        and history["train_rounds"] == len(train.iloc[fit][["demo_sha256", "round"]].drop_duplicates()))
    audit.check(name + "_exact_checkpoint_source", (ROOT / history["source_model_file"]).resolve() == expected_source.resolve()
        and history["source_model_sha256"] == sha(expected_source))
    audit.check(name + "_reuse_does_not_create_model_copy", (folder / "model.joblib").exists() is (not reused))
    frozen_files(audit, name + "_artifact_", history["artifacts"], folder)
    model = joblib.load(expected_source)
    model_checks(audit, name, model, plan["parameters"], train.iloc[fit], features)
    fit_metrics, _ = prediction_checks(audit, name + "_train", folder / "train_predictions.parquet", model,
        train.iloc[fit], features, fit)
    val_metrics, probability = prediction_checks(audit, name + "_validation", folder / "validation_predictions.parquet", model,
        train.iloc[val], features, val)
    audit.metric_values(name + "_independent_training_metrics", fit_metrics, history["train"])
    audit.metric_values(name + "_independent_validation_metrics", val_metrics, history["validation"])
    del model
    return history, fit_metrics, val_metrics, probability


def curve_checks(audit, plan, train, features, splits, curve):
    audit.check("curve_no_controls_no_parameter_search", curve["monitoring_used"] is False
        and curve["parameter_search"] is False and curve["full_endpoint_reused"] is True
        and curve["features"] == 136 and curve["fractions"] == FRACTIONS + [1.]
        and curve["subset_seeds"] == SEEDS)
    expected_runs = [(fraction, seed) for fraction in FRACTIONS for seed in SEEDS] + [(1., None)]
    audit.check("nine_subset_runs_plus_one_shared_full_endpoint", [(r["fraction"], r["seed"]) for r in curve["runs"]] == expected_runs)
    independent_runs = []
    full_fold_metrics = []
    for fraction, seed in expected_runs:
        run = next(r for r in curve["runs"] if r["fraction"] == fraction and r["seed"] == seed)
        directory = OUT / "curve" / ("full" if seed is None else f"seed_{seed}/fraction_{int(100 * fraction)}")
        audit.check(str(directory.relative_to(OUT)) + "_run_record_matches_report", read(directory / "run.json") == run)
        probability, coverage = np.full(len(train), np.nan), np.zeros(len(train), dtype=int)
        fitted_scores, validation_scores, train_sizes, train_rows = [], [], [], []
        audit.check(str(directory.relative_to(OUT)) + "_five_fold_records", len(run["folds"]) == 5)
        for number, (full_fit, val) in enumerate(splits, 1):
            fit = full_fit if seed is None else subset_indices(train, full_fit, number, seed, fraction)[2]
            history, fit_metrics, val_metrics, p = checkpoint_checks(audit, directory / f"fold_{number}",
                train, fit, val, features["baseline"], plan, number, seed, fraction, reused=seed is None)
            audit.check(f"curve_{fraction}_{seed}_fold{number}_history_record", run["folds"][number - 1] == history)
            probability[val], coverage[val] = p, coverage[val] + 1
            fitted_scores.append(fit_metrics)
            validation_scores.append(val_metrics)
            train_sizes.append(train.iloc[fit].demo_sha256.nunique())
            train_rows.append(len(fit))
        name = f"curve_fraction{fraction}_seed{seed}"
        audit.check(name + "_every_training_row_OOF_once", np.all(coverage == 1))
        saved = pd.read_parquet(directory / "oof_predictions.parquet")
        audit.rows(name + "_OOF_metadata", saved, train)
        audit.check(name + "_OOF_order", np.array_equal(saved.row_index, np.arange(len(train))))
        probability_check(audit, name + "_OOF_assembly", probability, saved.ct_probability)
        record = {"seed": seed, "fraction": fraction, "oof": scores(train, probability),
            "paired_gap_mean_pp": np.mean([100 * (f["accuracy"] - v["accuracy"])
                for f, v in zip(fitted_scores, validation_scores)])}
        for side, metrics in [("train", fitted_scores), ("validation", validation_scores)]:
            for metric in ["accuracy", "brier"]:
                record[f"fold_{side}_{metric}_mean"] = np.mean([m[metric] for m in metrics])
        audit.metric_values(name + "_independent_run_metrics", record, run)
        record["train_demos"], record["train_states"] = train_sizes, train_rows
        independent_runs.append(record)
        if seed is None:
            old_oof = pd.read_parquet(OLD / "validation_predictions.parquet")
            probability_check(audit, "full_endpoint_matches_original_OOF", probability, old_oof.ct_probability)
            full_fold_metrics = validation_scores
        print("Verified curve:", fraction, seed, flush=True)
    audit.check("four_curve_points", len(curve["points"]) == 4)
    for index, fraction in enumerate(FRACTIONS + [1.]):
        chosen = [run for run in independent_runs if run["fraction"] == fraction]
        sizes = [value for run in chosen for value in run["train_demos"]]
        rows = [value for run in chosen for value in run["train_states"]]
        expected = {"fraction": fraction, "repeats": 1 if fraction == 1 else 3,
            "fold_models": 5 if fraction == 1 else 15, "new_fits": 0 if fraction == 1 else 15,
            "train_demos_min": min(sizes), "train_demos_max": max(sizes), "train_demos_mean": np.mean(sizes),
            "train_states_min": min(rows), "train_states_max": max(rows),
            "paired_gap_mean_pp": np.mean([run["paired_gap_mean_pp"] for run in chosen])}
        for side in ["train", "validation", "oof"]:
            for metric in ["accuracy", "brier"]:
                values = [run["oof"][metric] if side == "oof" else run[f"fold_{side}_{metric}_mean"] for run in chosen]
                for suffix, operation in [("mean", np.mean), ("min", np.min), ("max", np.max)]:
                    expected[f"{side}_{metric}_{suffix}"] = operation(values)
        audit.metric_values(f"curve_fraction{fraction}_independent_aggregation", expected, curve["points"][index])
    return full_fold_metrics


def height_cv_checks(audit, plan, selection, comparison, train, features, splits, baseline_fold_metrics):
    probability, coverage = np.full(len(train), np.nan), np.zeros(len(train), dtype=int)
    audit.check("five_height_fold_records", len(selection["height_folds"]) == len(comparison["height_fold_deltas"]) == 5)
    for number, (fit, val) in enumerate(splits, 1):
        history, _, val_metrics, p = checkpoint_checks(audit, OUT / "height" / f"fold_{number}",
            train, fit, val, features["height"], plan, number)
        audit.check(f"height_fold{number}_saved_history", history == selection["height_folds"][number - 1])
        old = baseline_fold_metrics[number - 1]
        audit.metric_values(f"height_fold{number}_paired_baseline_delta", {"fold": number,
            "accuracy_delta_pp": 100 * (val_metrics["accuracy"] - old["accuracy"]),
            "brier_delta": val_metrics["brier"] - old["brier"]}, comparison["height_fold_deltas"][number - 1])
        probability[val], coverage[val] = p, coverage[val] + 1
    audit.check("height_each_training_row_OOF_once", np.all(coverage == 1))
    saved = pd.read_parquet(OUT / "height/validation_predictions.parquet")
    audit.rows("height_OOF_metadata", saved, train)
    audit.check("height_OOF_indices", np.array_equal(saved.row_index, np.arange(len(train))))
    probability_check(audit, "height_OOF_assembly", probability, saved.ct_probability)
    old = pd.read_parquet(OLD / "validation_predictions.parquet")
    independent = {"baseline": scores(train, old.ct_probability), "height": scores(train, probability)}
    for variant in ["baseline", "height"]:
        audit.metric_values(variant + "_independent_OOF_selection_metrics", independent[variant], selection["oof_models"][variant])
        audit.metric_values(variant + "_independent_OOF_comparison_metrics", independent[variant], comparison["oof_models"][variant])
    selected = choose(independent, ["baseline", "height"])
    audit.check("height_or_original_selected_by_pooled_OOF_only", selected == selection["selected_variant"] == comparison["selected_variant"])
    return selected


def final_checks(audit, plan, comparison, selection, frames, features, selected):
    report = read(OUT / "height/position_model_metrics.json")
    audit.check("height_report_schema_and_frozen_selection", report["feature_set"] == "height"
        and report["tuning"] is False and report["selected_for_use"] is (selected == "height")
        and report["selected_parameters"] == plan["parameters"]
        and report["state_features"] == report["features"]["С позициями"] == features["height"]
        and report["dataset_sha256"] == sha(DATA / "position_states.parquet")
        and report["evaluation"] == {"parameter_search": False, "monitoring_used_for_selection": False, "fresh_holdout": False})
    for variant, directory in [("baseline", OLD), ("height", OUT / "height")]:
        bundle = joblib.load(directory / "position_model.joblib")
        audit.check(variant + "_final_feature_order", bundle["features"] == features[variant])
        model_checks(audit, variant + "_final", bundle["model"], plan["parameters"], frames["train"], features[variant])
        if variant == "height":
            audit.check("height_final_bundle_plan_and_selection", bundle["parameters"] == plan["parameters"]
                and bundle["plan_sha256"] == selection["plan_sha256"] and bundle["selected_for_use"] is (selected == "height")
                and bundle["feature_set"] == "height" and bundle["dataset_sha256"] == sha(DATA / "position_states.parquet"))
        for role, field, filename in [("train", "train_models", "train_predictions.parquet"),
                ("test", "monitoring9_models", "test_predictions.parquet"),
                ("holdout", "models", "reused5_predictions.parquet")]:
            frame = frames[role]
            if variant == "baseline" and role == "train":
                probability = bundle["model"].predict_proba(frame[features[variant]])[:, 1]
                calculated = scores(frame, probability)
            else:
                calculated, probability = prediction_checks(audit, variant + "_final_" + role, directory / filename,
                    bundle["model"], frame, features[variant], np.arange(len(frame)), require_row_index=variant != "baseline")
            audit.metric_values(variant + "_final_" + role + "_independent_metrics", calculated, comparison[field][variant])
            if variant == "height":
                saved_metric = {"train": report["models"]["С позициями"]["training_metrics"],
                    "test": report["models"]["С позициями"], "holdout": report["reused5_metrics"]}[role]
                audit.metric_values("height_standard_report_" + role, calculated, saved_metric)
                if role == "train":
                    audit.metric_values("height_training_metrics_file", calculated, read(OUT / "height/train_metrics.json"))
        del bundle


def history_checks(audit):
    manifest = read(OUT / "baseline_preservation.json")
    archive = read(ROOT / "data/history/before_learning_height/experiment_history.json")
    current = read(ROOT / "experiment_history.json")
    audit.check("archive_has_twenty_old_runs", manifest["prior_history_runs"] == len(archive["runs"]) == 20)
    audit.check("twenty_old_history_records_exact", current["runs"][:20] == archive["runs"])
    audit.check("only_height_appended_no_curve_pseudoruns", len(current["runs"]) == len({run["id"] for run in current["runs"]}) == 21)
    source = OUT / "height/position_model_metrics.json"
    added = current["runs"][-1]
    audit.check("new_history_uses_actual_height_report", added["source_file"] == source.relative_to(ROOT).as_posix()
        and added["source_sha256"] == sha(source) and added["feature_set"] == "height")
    frozen_files(audit, "preserved_", manifest["artifacts"])
    return len(manifest["artifacts"])


def verify():
    audit = Audit()
    result = {"passed": False, "experiment": "hgb_learning_height"}
    try:
        if not (OUT / "comparison.json").exists() or len(read(ROOT / "experiment_history.json")["runs"]) != 21:
            raise ValueError("Wait for completed frozen evaluation and the twenty-first history record")
        plan, selection, complete, comparison = [read(OUT / name) for name in
            ["plan.json", "selection.json", "training_complete.json", "comparison.json"]]
        plan_sha = sha(OUT / "plan.json")
        result.update(plan_sha256=plan_sha, comparison_sha256=sha(OUT / "comparison.json"),
            verifier_sha256=sha(Path(__file__)), training_manifest_sha256=sha(OUT / "training_complete.json"))
        audit.check("same_frozen_plan_everywhere", all(record["plan_sha256"] == plan_sha for record in [selection, complete, comparison]))
        frozen_files(audit, "input_", plan["inputs"])
        frozen_files(audit, "completed_training_", complete["artifacts"])
        audit.check("original_parameters_without_new_search", plan["parameters"] == read(OLD / "selection.json")["selected_parameters"]
            and plan["parameters"] == comparison["parameters"] == selection["parameters"]
            and plan["parameter_search"] is False and comparison["parameter_search"] is False
            and plan["scaler_used"] is False and plan["native_early_stopping"] is False)
        audit.check("height_selection_frozen_before_any_control", selection["monitoring_used_for_selection"] is False
            and complete["monitoring_inference_performed"] is False
            and comparison["monitoring_used_for_selection"] is False and comparison["fresh_holdout"] is False
            and comparison["baseline_predictions_reused"] is True)
        audit.check("all_states_fixed_threshold_and_seed_plan", comparison["all_original_states_kept"] is True
            and plan["all_original_states_kept"] is True and plan["threshold"] == comparison["threshold"] == .5
            and plan["fractions"] == FRACTIONS + [1.] and plan["subset_seeds"] == SEEDS)
        budget = {"curve_fits": 45, "height_cv_fits": 5, "height_final_fits": 1, "baseline_fold_models_reused": 5}
        audit.check("51_new_fits_plus5_reused_models", plan["budget"] == budget
            and all(complete["training"][key] == value for key, value in budget.items())
            and complete["training"]["total_new_fits"] == 51
            and len(list(OUT.rglob("model.joblib"))) == 50
            and len(list(OUT.rglob("position_model.joblib"))) == 1)
        states = pd.read_parquet(DATA / "position_states.parquet")
        features = plan["features"]
        max_height_error = height_data_checks(audit, states, features)
        frames = {name: states[states.split.eq(name)].reset_index(drop=True) for name in ["train", "test", "holdout"]}
        audit.check("same_full56_9_5_population", [frame.demo_sha256.nunique() for frame in frames.values()] == [56, 9, 5]
            and [len(frame) for frame in frames.values()] == [22808, 3948, 2334])
        groups = [set(frame.demo_sha256) for frame in frames.values()]
        audit.check("no_demo_crosses_roles", all(groups[a].isdisjoint(groups[b]) for a in range(3) for b in range(a + 1, 3))
            and states.groupby("demo_sha256").split.nunique().eq(1).all())
        audit.check("unique_hash_filename_mapping", states.groupby("demo_sha256").demo_filename.nunique().eq(1).all()
            and states.groupby("demo_filename").demo_sha256.nunique().eq(1).all())
        audit.check("counts_consistent", plan["counts"] == complete["counts"] == comparison["counts"])
        audit.check("baseline_and_height_variants_only", comparison["variant_order"] == plan["variant_order"] == ["baseline", "height"]
            and [comparison["variants"][v]["feature_count"] for v in ["baseline", "height"]] == [136, 159])
        train = frames["train"]
        splits = fold_plan_checks(audit, plan, train)
        curve = read(OUT / "curve/report.json")
        audit.check("published_curve_identical_to_frozen_diagnostic", comparison["learning_curve"] == curve)
        full_fold_metrics = curve_checks(audit, plan, train, features, splits, curve)
        selected = height_cv_checks(audit, plan, selection, comparison, train, features, splits, full_fold_metrics)
        audit.check("completion_keeps_training_only_selection", complete["selected_variant"] == selected)
        final_checks(audit, plan, comparison, selection, frames, features, selected)
        preserved = history_checks(audit)
        frozen_files(audit, "input_still_frozen_", plan["inputs"])
        audit.check("plan_still_frozen", sha(OUT / "plan.json") == plan_sha)
        result.update(passed=True, old_artifacts_verified=preserved,
            plan_sha256=plan_sha, comparison_sha256=sha(OUT / "comparison.json"), selected_variant=selected,
            classifier_fits_during_audit=0, curve_new_checkpoints_verified=45, reused_full_checkpoints_verified=5,
            height_fold_checkpoints_verified=5, height_states_recomputed=len(states),
            max_height_recomputation_absolute_error=max_height_error)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result.update(checks=len(audit.checks), conditions=audit.checks)
        write_json(OUT / "verification.json", result)
    print({key: value for key, value in result.items() if key != "conditions"}, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        verify()
