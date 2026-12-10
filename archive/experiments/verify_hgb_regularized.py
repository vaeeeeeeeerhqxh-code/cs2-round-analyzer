"""Independently audit saved HGB regularization stages; never fit a model.

Run after training, frozen monitoring evaluation, and the twentieth history
entry are complete. Old artifacts are read only; this writes verification.json
in the dedicated regularization directory.
"""

import itertools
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
OUT = ROOT / "data/position_dataset_70/tactical/hgb_regularized"
OLD = ROOT / "data/position_dataset_70/tactical/hgb"
ITERATIONS = [25, 50, 100, 200]


def winner(results, order):
    """Independent reconstruction of accuracy/Brier/fixed-order selection."""
    accuracy = max(results[name]["accuracy"] for name in order)
    eligible = [name for name in order if accuracy - results[name]["accuracy"] <= 1e-12]
    return min(eligible, key=lambda name: (results[name]["round_weighted_brier"], order.index(name)))


def assert_vector(audit, name, actual, saved):
    actual, saved = np.asarray(actual), np.asarray(saved)
    audit.probabilities(name + "_valid", saved, len(actual))
    audit.check(name + "_exact_checkpoint_predictions", np.allclose(actual, saved, rtol=0, atol=1e-14))


def model_checks(audit, name, model, parameters, fitting, features, binner):
    actual = model.get_params(deep=False)
    audit.check(name + "_native_numeric_HGB_no_scaler", type(model) is HistGradientBoostingClassifier
        and getattr(model, "_preprocessor", None) is None)
    audit.check(name + "_exact_planned_parameters", all(actual[key] == value for key, value in parameters.items()))
    audit.check(name + "_fixed_budget_no_random_early_stopping", actual["early_stopping"] is False
        and not model.do_early_stopping_ and model.n_iter_ == parameters["max_iter"]
        and actual["random_state"] == 42 and actual["max_bins"] == 255)
    audit.check(name + "_ordered136_features_and_classes", list(model.feature_names_in_) == features
        and model.n_features_in_ == 136 and np.array_equal(model.classes_, [0, 1]))
    native = model._bin_mapper
    audit.check(name + "_binning_fitted_to_training_partition_only", native.n_bins == 256
        and not np.any(native.is_categorical_)
        and np.array_equal(native.n_bins_non_missing_, binner["counts"])
        and all(np.array_equal(left, right) for left, right in zip(native.bin_thresholds_, binner["thresholds"])))
    positive = np.average(fitting.ct_win.to_numpy(float), weights=weights(fitting))
    audit.check(name + "_round_weighted_training_prior", np.allclose(model._baseline_prediction,
        np.log(positive / (1 - positive)), rtol=0, atol=1e-12))


def stages(model, frame, features):
    result = {}
    for number, probability in enumerate(model.staged_predict_proba(frame[features]), 1):
        if number in ITERATIONS:
            result[number] = probability[:, 1].copy()
    return result


def cv_checks(audit, plan, selection, train, features):
    configs, order = plan["configs"], plan["candidate_order"]
    expected_grid = set(itertools.product([.1], [3, 5, 7], [100, 300], [10, 50]))
    expected_grid |= set(itertools.product([.05], [3, 5, 7], [200], [10, 50]))
    actual_grid = {(c["parameters"]["learning_rate"], c["parameters"]["max_leaf_nodes"],
                    c["parameters"]["min_samples_leaf"], c["parameters"]["l2_regularization"]) for c in configs}
    expected_order = ["baseline"] + [f'{config["id"]}_iter_{iteration}' for config in configs for iteration in ITERATIONS]
    audit.check("exact18_configs72_new_global_candidates_plus_baseline", len(configs) == len({c["id"] for c in configs}) == 18
        and actual_grid == expected_grid and order == expected_order and len(order) == 73 and plan["iterations"] == ITERATIONS)
    audit.check("all_CV_models_have_identical_200_iteration_cap", all(c["parameters"]["max_iter"] == 200
        and c["parameters"]["early_stopping"] is False for c in configs))
    splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
        train[features], train.ct_win, train.demo_filename))
    baseline_choice = read(OLD / "selection.json")["selected_candidate"]
    audit.check("exactly_five_frozen_folds", len(plan["folds"]) == 5)
    binners, baseline_fit_scores, baseline_val_scores = {}, [], []
    for number, (fit, val) in enumerate(splits, 1):
        fold = plan["folds"][number - 1]
        audit.check(f"fold{number}_same_grouped_split_and_indices", fold["fold"] == number
            and fold["fit_row_indices"] == fit.tolist() and fold["validation_row_indices"] == val.tolist()
            and fold["train_demos"] == sorted(train.iloc[fit].demo_filename.unique())
            and fold["validation_demos"] == sorted(train.iloc[val].demo_filename.unique())
            and set(fold["train_demos"]).isdisjoint(fold["validation_demos"]))
        old_folder = OLD / "candidates" / baseline_choice / f"fold_{number}"
        old_fold = pd.read_parquet(old_folder / "validation_predictions.parquet")
        audit.rows(f"fold{number}_same_as_original_HGB", old_fold, train.iloc[val])
        audit.check(f"fold{number}_same_original_indices", np.array_equal(old_fold.row_index, val))
        binners[number] = expected_binner(train.iloc[fit], features)
        baseline_model = joblib.load(old_folder / "model.joblib")
        model_checks(audit, f"baseline_fold{number}", baseline_model, plan["baseline_parameters"], train.iloc[fit], features, binners[number])
        baseline_train_probability = baseline_model.predict_proba(train.iloc[fit][features])[:, 1]
        baseline_validation_probability = baseline_model.predict_proba(train.iloc[val][features])[:, 1]
        assert_vector(audit, f"baseline_fold{number}_stored_validation", baseline_validation_probability, old_fold.ct_probability)
        baseline_fit_scores.append(scores(train.iloc[fit], baseline_train_probability))
        baseline_val_scores.append(scores(train.iloc[val], baseline_validation_probability))
        del baseline_model
    oof = pd.read_parquet(OUT / "oof_all.parquet")
    audit.rows("all_OOF_rows_match_frozen_training", oof, train)
    audit.check("all_OOF_rows_unique_complete", len(oof) == len(train)
        and np.array_equal(oof.row_index, np.arange(len(train)))
        and not oof.duplicated(["demo_sha256", "tick"]).any())
    audit.check("only_planned_probability_columns", list(oof.columns) == METADATA + ["row_index"] + order)
    old_oof = pd.read_parquet(OLD / "validation_predictions.parquet")
    audit.rows("baseline_OOF_alignment", old_oof, train)
    audit.check("baseline_OOF_reused_unchanged", np.array_equal(oof.baseline, old_oof.ct_probability))
    records, recomputed = selection["validation_candidates"], {}
    audit.check("selection_candidate_order_matches_plan", list(records) == order)
    audit.metric_values("baseline_fold_train_gap_recomputed", {
        "fold_train_accuracy_mean": np.mean([value["accuracy"] for value in baseline_fit_scores]),
        "fold_train_brier_mean": np.mean([value["brier"] for value in baseline_fit_scores]),
        "fold_gap_mean_pp": np.mean([100 * (fit["accuracy"] - val["accuracy"])
            for fit, val in zip(baseline_fit_scores, baseline_val_scores)])}, records["baseline"])
    for name in order:
        audit.probabilities(name + "_valid_OOF", oof[name], len(train))
        recomputed[name] = scores(train, oof[name])
        audit.metric_values(name + "_independent_pooled_OOF_metrics", recomputed[name], records[name])
    for config in configs:
        fold_training = {iteration: [] for iteration in ITERATIONS}
        fold_validation = {iteration: [] for iteration in ITERATIONS}
        coverage = np.zeros(len(train), dtype=int)
        for number, (fit, val) in enumerate(splits, 1):
            name = f'{config["id"]}_fold{number}'
            folder = OUT / "configs" / config["id"] / f"fold_{number}"
            history = read(folder / "history.json")
            audit.check(name + "_whole_demo_membership", history["fold"] == number
                and history["train_demos"] == sorted(train.iloc[fit].demo_filename.unique())
                and history["validation_demos"] == sorted(train.iloc[val].demo_filename.unique()))
            for relative, expected in history["artifacts"].items():
                audit.check(name + "_frozen_" + relative, sha(folder / relative) == expected)
            saved = pd.read_parquet(folder / "validation_predictions.parquet")
            audit.rows(name + "_row_alignment", saved, train.iloc[val])
            audit.check(name + "_indices", np.array_equal(saved.row_index, val))
            model = joblib.load(folder / "model.joblib")
            model_checks(audit, name, model, config["parameters"], train.iloc[fit], features, binners[number])
            predictions = stages(model, train.iloc[val], features)
            training = stages(model, train.iloc[fit], features)
            audit.check(name + "_all_four_fixed_prefixes", list(predictions) == list(training) == ITERATIONS)
            for iteration in ITERATIONS:
                candidate = f'{config["id"]}_iter_{iteration}'
                parameters = {**config["parameters"], "max_iter": iteration}
                audit.check(candidate + f"_fold{number}_global_iteration_parameters", records[candidate]["parameters"] == parameters)
                assert_vector(audit, name + f"_iter{iteration}", predictions[iteration], saved[f"p_iter_{iteration}"])
                audit.check(name + f"_iter{iteration}_OOF_placement", np.array_equal(saved[f"p_iter_{iteration}"].to_numpy(), oof[candidate].to_numpy()[val]))
                validation_metrics = scores(train.iloc[val], predictions[iteration])
                training_metrics = scores(train.iloc[fit], training[iteration])
                audit.metric_values(name + f"_iter{iteration}_validation_metrics", validation_metrics, history["stages"][str(iteration)]["validation"])
                audit.metric_values(name + f"_iter{iteration}_training_metrics", training_metrics, history["stages"][str(iteration)]["train"])
                fold_training[iteration].append(training_metrics)
                fold_validation[iteration].append(validation_metrics)
            coverage[val] += 1
            del model
        audit.check(config["id"] + "_each_training_row_validated_once", np.all(coverage == 1))
        for iteration in ITERATIONS:
            candidate = f'{config["id"]}_iter_{iteration}'
            train_accuracy = np.mean([value["accuracy"] for value in fold_training[iteration]])
            validation_accuracy = np.mean([value["accuracy"] for value in fold_validation[iteration]])
            audit.metric_values(candidate + "_independent_fold_train_gap", {
                "fold_train_accuracy_mean": train_accuracy,
                "fold_train_brier_mean": np.mean([value["brier"] for value in fold_training[iteration]]),
                "fold_gap_mean_pp": 100 * (train_accuracy - validation_accuracy)}, records[candidate])
        print("Verified stages:", config["id"], flush=True)
    chosen, best_new = winner(recomputed, order), winner(recomputed, order[1:])
    audit.check("one_global_config_and_iteration_selected_on_OOF", chosen == selection["selected_candidate"]
        and best_new == selection["best_new_candidate"])
    audit.check("baseline_remains_eligible", selection["selected_variant"] == ("baseline" if chosen == "baseline" else "regularized"))
    audit.check("final_fit_parameters_are_best_new_even_if_baseline_wins", selection["selected_parameters"] == records[best_new]["parameters"])
    selected_oof = pd.read_parquet(OUT / "validation_predictions.parquet")
    audit.rows("best_new_OOF_row_alignment", selected_oof, train)
    audit.check("final_best_new_OOF_vector", np.array_equal(selected_oof.row_index, np.arange(len(train)))
        and np.array_equal(selected_oof.ct_probability, oof[best_new]))
    return chosen, best_new, recomputed


def preserved_checks(audit):
    preserved = read(OUT / "baseline_preservation.json")
    archived = read(ROOT / "data/history/before_hgb_regularization/experiment_history.json")
    current = read(ROOT / "experiment_history.json")
    audit.check("archive_contains_nineteen_old_runs", preserved["prior_history_runs"] == len(archived["runs"]) == 19)
    audit.check("history_old_nineteen_records_unchanged", current["runs"][:19] == archived["runs"])
    audit.check("history_one_new_unique_run", len(current["runs"]) == len({run["id"] for run in current["runs"]}) == 20)
    for relative, expected in preserved["artifacts"].items():
        audit.check("preserved_" + relative, sha(ROOT / relative) == expected)
    source = OUT / "position_model_metrics.json"
    runs = [run for run in current["runs"] if run["source_file"] == source.relative_to(ROOT).as_posix()]
    audit.check("best_new_has_exactly_one_history_record", len(runs) == 1)
    audit.check("history_report_hash", runs[0]["source_sha256"] == sha(source))
    return len(preserved["artifacts"])


def verify():
    audit = Audit()
    result = {"passed": False, "experiment": "hgb_regularization"}
    try:
        if not (OUT / "comparison.json").exists() or len(read(ROOT / "experiment_history.json")["runs"]) != 20:
            raise ValueError("Wait for frozen evaluation and twentieth history record before auditing")
        plan, selection, complete, comparison = [read(OUT / filename) for filename in
            ["plan.json", "selection.json", "training_complete.json", "comparison.json"]]
        plan_sha = sha(OUT / "plan.json")
        audit.check("all_records_reference_identical_frozen_plan", all(item["plan_sha256"] == plan_sha
            for item in [selection, complete, comparison]))
        for relative, expected in plan["inputs"].items():
            audit.check("frozen_input_" + relative, sha(ROOT / relative) == expected)
        for relative, expected in complete["artifacts"].items():
            audit.check("completed_training_" + relative, sha(ROOT / relative) == expected)
        audit.check("bounded90_CV_fits_plus_one_best_new_fit", plan["budget"]
            == {"configs": 18, "new_candidates": 72, "cv_fits": 90, "final_fits": 1}
            and all(complete["training"][key] == value for key, value in plan["budget"].items()))
        audit.check("all_selection_frozen_before_monitoring", complete["monitoring_inference_performed"] is False
            and selection["monitoring_used_for_selection"] is False and selection["test_used_for_selection"] is False
            and selection["gap_used_for_selection"] is False and plan["gap_used_for_selection"] is False
            and comparison["monitoring_used_for_selection"] is False and comparison["fresh_holdout"] is False)
        audit.check("unchanged_population_features_and_fixed_threshold", plan["threshold"] == comparison["threshold"] == .5
            and comparison["features_unchanged"] and comparison["baseline_predictions_reused"]
            and comparison["all_original_states_kept"] and comparison["gap_used_for_selection"] is False
            and plan["scaler_used"] is False and plan["native_early_stopping"] is False)
        tuning_plan = read(ROOT / "tuning_plan.json")
        states = pd.read_parquet(ROOT / tuning_plan["dataset"]["states"])
        frames = {"train": states[states.split.eq("train")].reset_index(drop=True),
                  "test": states[states.split.eq("test")].reset_index(drop=True),
                  "holdout": states[states.split.eq("holdout")].reset_index(drop=True)}
        train, features = frames["train"], list(TACTICAL_FEATURES)
        audit.check("exact136_features_without_metadata_or_target", len(features) == 136 and features == plan["features"]
            and not set(features).intersection(METADATA))
        audit.check("original_full56_9_5_population_not_event_gated",
            [frame.demo_sha256.nunique() for frame in frames.values()] == [56, 9, 5]
            and [len(frame) for frame in frames.values()] == [22808, 3948, 2334])
        groups = [set(frame.demo_sha256) for frame in frames.values()]
        audit.check("roles_separate_by_entire_demo", all(groups[a].isdisjoint(groups[b]) for a in range(3) for b in range(a + 1, 3))
            and states.groupby("demo_sha256").split.nunique().eq(1).all())
        audit.check("demo_filename_hash_mapping_unique", states.groupby("demo_sha256").demo_filename.nunique().eq(1).all()
            and states.groupby("demo_filename").demo_sha256.nunique().eq(1).all())
        audit.check("all_numeric_predictors_finite", np.isfinite(states[features].to_numpy(float)).all())
        audit.check("counts_match_across_records", plan["counts"] == complete["counts"] == comparison["counts"])
        chosen, best_new, oof_metrics = cv_checks(audit, plan, selection, train, features)
        audit.check("all_records_use_same_frozen_global_choice", chosen == complete["selected_candidate"] == comparison["selected_candidate"]
            and best_new == complete["best_new_candidate"] == comparison["best_new_candidate"]
            and selection["selected_variant"] == complete["selected_variant"] == comparison["selected_variant"])
        audit.check("two_comparison_variants", comparison["variant_order"] == ["baseline", "regularized"]
            and list(comparison["variants"]) == ["baseline", "regularized"])
        full_binner = expected_binner(train, features)
        report = read(OUT / "position_model_metrics.json")
        for variant, directory, candidate in [("baseline", OLD, "baseline"), ("regularized", OUT, best_new)]:
            bundle = joblib.load(directory / "position_model.joblib")
            parameters = plan["baseline_parameters"] if variant == "baseline" else selection["selected_parameters"]
            audit.check(variant + "_bundle_features", bundle["features"] == features)
            model_checks(audit, variant + "_final", bundle["model"], parameters, train, features, full_binner)
            audit.metric_values(variant + "_comparison_OOF", oof_metrics[candidate], comparison["oof_models"][variant])
            if variant == "regularized":
                audit.check("best_new_bundle_selection_metadata", bundle["selected_candidate"] == best_new
                    and bundle["selected_parameters"] == parameters and bundle["plan_sha256"] == plan_sha
                    and bundle["selected_for_use"] == (selection["selected_variant"] == "regularized"))
            for role, field, filename in [("train", "train_models", "train_predictions.parquet"),
                    ("test", "monitoring9_models", "test_predictions.parquet"),
                    ("holdout", "models", "reused5_predictions.parquet")]:
                frame = frames[role]
                probability = bundle["model"].predict_proba(frame[features])[:, 1]
                computed = scores(frame, probability)
                audit.metric_values(variant + "_" + role + "_independent_metrics", computed, comparison[field][variant])
                if variant == "baseline" and role == "train":
                    continue
                saved = pd.read_parquet(directory / filename)
                audit.rows(variant + "_" + role + "_prediction_alignment", saved, frame)
                assert_vector(audit, variant + "_" + role, probability, saved.ct_probability)
                if variant == "regularized" and role == "test":
                    audit.metric_values("standard_report_nine_demo_metrics", computed, report["models"]["С позициями"])
                if variant == "regularized" and role == "train":
                    audit.metric_values("training_metrics_independent", computed, read(OUT / "train_metrics.json"))
            del bundle
        audit.check("standard_report_identifies_best_new_candidate", report["selected_candidate"] == best_new
            and report["selected_parameters"] == selection["selected_parameters"]
            and report["selected_for_use"] == (selection["selected_variant"] == "regularized")
            and report["features"]["С позициями"] == features and report["state_features"] == features
            and report["evaluation"] == {"monitoring_used_for_selection": False, "fresh_holdout": False})
        preserved_count = preserved_checks(audit)
        # Repeat immutable-input checks after all checkpoint loading and scoring.
        for relative, expected in plan["inputs"].items():
            audit.check("input_still_frozen_" + relative, sha(ROOT / relative) == expected)
        result.update(passed=True, old_artifacts_verified=preserved_count, plan_sha256=plan_sha,
            comparison_sha256=sha(OUT / "comparison.json"), selected_candidate=chosen,
            best_new_candidate=best_new, classifier_fits_during_audit=0,
            staged_models_verified=90, staged_candidates_verified=72)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result.update(checks=len(audit.checks), conditions=audit.checks)
        write_json(OUT / "verification.json", result)
    print({key: value for key, value in result.items() if key not in {"conditions"}}, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        verify()
