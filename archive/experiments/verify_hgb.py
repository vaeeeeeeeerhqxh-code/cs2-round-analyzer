"""Independent post-evaluation audit of the bounded tactical HGB experiment.

Never fits a classifier. Reconstructs native binning from training partitions,
reloads only the selected model on the nine monitoring demos, and recomputes
the five-demo scores from stored probabilities without new inference there.
Run only after evaluation and the seventeenth history entry are complete.
"""

import itertools
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble._hist_gradient_boosting.binning import _find_binning_thresholds
from sklearn.metrics import (accuracy_score, brier_score_loss, classification_report,
                             confusion_matrix, log_loss, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from tactical_features import TACTICAL_FEATURES

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/position_dataset_70/tactical/hgb"
METADATA = ["demo_filename", "demo_sha256", "split", "cohort", "round", "tick", "ct_win"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weights(frame):
    # Independently key rounds by content hash, not the trainer's filenames.
    count = frame.groupby(["demo_sha256", "round"])["tick"].transform("size").to_numpy(float)
    result = 1 / count
    return result / result.mean()


def scores(frame, probability):
    y, p = frame.ct_win.to_numpy(), np.asarray(probability, dtype=np.float64)
    predicted, w = p >= .5, weights(frame)
    return {"accuracy": float(accuracy_score(y, predicted)), "brier": float(brier_score_loss(y, p)),
            "round_weighted_accuracy": float(accuracy_score(y, predicted, sample_weight=w)),
            "round_weighted_brier": float(brier_score_loss(y, p, sample_weight=w)),
            "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(), "states": len(y),
            "classification_report": classification_report(y, predicted, labels=[0, 1],
                target_names=["T", "CT"], zero_division=0, output_dict=True)}


def detailed_scores(frame, probability):
    p = np.asarray(probability, dtype=np.float64)
    result = {**scores(frame, p), "per_demo": {}}
    for name, subset in frame.groupby("demo_filename", sort=True):
        result["per_demo"][name] = scores(subset, p[subset.index.to_numpy()])
    first = frame.sort_values("tick").drop_duplicates(["demo_sha256", "round"])
    first_p = p[first.index.to_numpy()]
    result.update(round_start_accuracy=float(accuracy_score(first.ct_win, first_p >= .5)),
                  round_start_brier=float(brier_score_loss(first.ct_win, first_p)))
    result["phases"] = {}
    for label, mask in [("5v5", frame.ct_alive.eq(5) & frame.t_alive.eq(5)),
                        ("preplant", frame.bomb_planted.eq(0)), ("postplant", frame.bomb_planted.eq(1))]:
        if mask.any():
            result["phases"][label] = scores(frame.loc[mask], p[mask.to_numpy()])
    return result


class Audit:
    def __init__(self):
        self.checks = []

    def check(self, name, condition):
        self.checks.append({"name": name, "passed": bool(condition)})
        if not condition:
            raise ValueError(name)

    def rows(self, name, actual, expected):
        pd.testing.assert_frame_equal(actual[METADATA].reset_index(drop=True), expected[METADATA].reset_index(drop=True), check_exact=True)
        self.check(name, True)

    def probabilities(self, name, values, expected_length):
        p = np.asarray(values, dtype=np.float64)
        self.check(name, p.shape == (expected_length,) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all())

    def metric_values(self, name, actual, saved):
        def equal(left, right):
            if isinstance(left, dict):
                return all(key in right and equal(value, right[key]) for key, value in left.items())
            if left is None or isinstance(left, list):
                return left == right
            return abs(float(left) - float(right)) <= 1e-10
        self.check(name, equal(actual, saved))


def expected_binner(frame, features):
    # Pure weighted-quantile computation, not estimator/preprocessor.fit().
    # 22,808 rows are below native HGB's200,000-row subsampling threshold.
    # Cache five FIT partitions (+one full train), not90 classifier refits.
    raw, w = frame[features].to_numpy(dtype=np.float64), weights(frame)
    thresholds = [_find_binning_thresholds(raw[:, index], 255, sample_weight=w)
                  for index in range(raw.shape[1])]
    return {"thresholds": thresholds, "counts": np.array([len(values) + 1 for values in thresholds], dtype=np.uint32)}


def audit_model(audit, prefix, model, parameters, fitting, features, expected):
    audit.check(prefix + "_native_HGB_without_pipeline_or_scaler", type(model) is HistGradientBoostingClassifier
                and getattr(model, "_preprocessor", None) is None)
    actual = model.get_params(deep=False)
    audit.check(prefix + "_all_preregistered_parameters_actual", all(actual[key] == value for key, value in parameters.items()))
    audit.check(prefix + "_no_internal_random_validation", actual["early_stopping"] is False
                and not model.do_early_stopping_ and model.n_iter_ == 200 and actual["max_iter"] == 200
                and actual["min_samples_leaf"] == 40 and actual["random_state"] == 42)
    audit.check(prefix + "_feature_order_and_classes", list(model.feature_names_in_) == features
                and model.n_features_in_ == 136 and np.array_equal(model.classes_, [0, 1]))
    native = model._bin_mapper
    audit.check(prefix + "_native_binner_all_numeric", native.n_bins == 256
                and not np.any(native.is_categorical_) and len(native.bin_thresholds_) == 136)
    audit.check(prefix + "_native_binner_fitted_exact_training_partition",
                np.array_equal(native.n_bins_non_missing_, expected["counts"])
                and all(np.array_equal(left, right) for left, right in zip(native.bin_thresholds_, expected["thresholds"])))
    weighted_positive = np.average(fitting.ct_win.to_numpy(float), weights=weights(fitting))
    log_odds = np.log(weighted_positive / (1 - weighted_positive))
    audit.check(prefix + "_initial_class_prior_from_fit_only", np.allclose(model._baseline_prediction, log_odds, rtol=0, atol=1e-12))


def audit_cv(audit, plan, train, selection, complete, features):
    configs = plan["candidates"]
    order = [candidate["id"] for candidate in configs]
    audit.check("exact_grid18_unique_ids", len(configs) == len(set(order)) == 18
        and {(c["learning_rate"], c["max_leaf_nodes"], c["l2_regularization"]) for c in configs}
        == set(itertools.product([.05, .1], [7, 15, 31], [0., 1., 10.])))
    fixed = {"max_iter": 200, "min_samples_leaf": 40, "early_stopping": False, "max_bins": 255, "random_state": 42}
    audit.check("fixed_training_budget_and_no_early_stopping", plan["budget"] == {"candidates": 18, "cv_fits": 90, "final_fits": 1}
        and all(all(c.get(key) == value for key, value in fixed.items()) for c in configs)
        and complete["training"]["cv_fits"] == 90 and complete["training"]["final_fits"] == 1)
    splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
        train[features], train.ct_win, train.demo_filename))
    expected = {i: expected_binner(train.iloc[fit], features) for i, (fit, _) in enumerate(splits, 1)}
    candidates = selection["validation_candidates"]
    audit.check("same18_preregistered_OOF_candidates", list(candidates) == order)
    recomputed = {}
    for candidate in configs:
        name = candidate["id"]
        parameters = {key: value for key, value in candidate.items() if key != "id"}
        directory = OUT / "candidates" / name
        record = candidates[name]
        audit.check(name + "_parameters_match_plan", record["parameters"] == parameters)
        oof = pd.read_parquet(directory / "validation_predictions.parquet")
        audit.rows(name + "_OOF_labels_order_and_train_roles", oof, train)
        audit.check(name + "_OOF_unique_complete_indices", len(oof) == len(train)
            and np.array_equal(oof.row_index, np.arange(len(train))) and not oof.duplicated(["demo_sha256", "tick"]).any())
        audit.probabilities(name + "_OOF_probabilities", oof.ct_probability, len(train))
        computed = scores(train, oof.ct_probability)
        audit.metric_values(name + "_pooled_OOF_metrics_independent", computed, record)
        audit.metric_values(name + "_candidate_metrics_file", computed, read(directory / "validation_metrics.json"))
        recomputed[name] = computed
        audit.check(name + "_five_fold_records", len(record["folds"]) == 5
            and [fold["fold"] for fold in record["folds"]] == [1, 2, 3, 4, 5])
        coverage = np.zeros(len(train), dtype=int)
        for index, (fit, val) in enumerate(splits, 1):
            prefix = f"{name}_fold{index}"
            folder = directory / f"fold_{index}"
            history = read(folder / "history.json")
            audit.check(prefix + "_selection_history_exact", record["folds"][index - 1] == history)
            fit_names, val_names = set(train.iloc[fit].demo_filename), set(train.iloc[val].demo_filename)
            audit.check(prefix + "_same_SGKF_train_only_groups", set(history["train_demos"]) == fit_names
                and set(history["validation_demos"]) == val_names and fit_names.isdisjoint(val_names)
                and history["fit_rows"] == len(fit))
            for artifact, digest in history["artifacts"].items():
                audit.check(prefix + "_frozen_" + artifact, sha(folder / artifact) == digest)
            prediction = pd.read_parquet(folder / "validation_predictions.parquet")
            audit.rows(prefix + "_fold_prediction_labels_keys", prediction, train.iloc[val])
            audit.check(prefix + "_OOF_placement", np.array_equal(prediction.row_index, val)
                and np.array_equal(prediction.ct_probability.to_numpy(), oof.ct_probability.to_numpy()[val]))
            coverage[val] += 1
            audit.metric_values(prefix + "_fold_metrics_independent", scores(train.iloc[val], prediction.ct_probability), history)
            audit.check(prefix + "_reported_native_binner_no_scaler", history["native_binner_fit_train_only"]
                and history["scaler_used"] is False and history["internal_validation_used"] is False and history["iterations"] == 200)
            model = joblib.load(folder / "model.joblib")
            audit_model(audit, prefix, model, parameters, train.iloc[fit], features, expected[index])
            del model
        audit.check(name + "_every_training_row_in_one_validation_fold", np.all(coverage == 1))
    best_accuracy = max(result["accuracy"] for result in recomputed.values())
    eligible = [name for name in order if best_accuracy - recomputed[name]["accuracy"] <= 1e-12]
    winner = min(eligible, key=lambda name: (recomputed[name]["round_weighted_brier"], order.index(name)))
    audit.check("winner_independent_pooled_accuracy_Brier_order", winner == selection["selected_candidate"] == complete["selected_candidate"])
    chosen = configs[order.index(winner)]
    audit.check("selected_parameters_exact_preregistered_winner", selection["selected_parameters"]
        == complete["selected_parameters"] == {key: value for key, value in chosen.items() if key != "id"})
    selected_oof = pd.read_parquet(OUT / "validation_predictions.parquet")
    candidate_oof = pd.read_parquet(OUT / "candidates" / winner / "validation_predictions.parquet")
    pd.testing.assert_frame_equal(selected_oof, candidate_oof, check_exact=True)
    audit.check("final_selected_OOF_exact_candidate_vector", True)
    return winner


def verify():
    audit, result = Audit(), {"status": "failed"}
    try:
        # This guard precedes all binner calculations/model loading/inference.
        # The root also explicitly authorizes executing this audit only now.
        history_path = ROOT / "experiment_history.json"
        history = read(history_path)
        if len(history["runs"]) != 17 or not (OUT / "monitoring_evaluation.json").exists():
            raise ValueError("Wait for HGB evaluation and the seventeenth history entry before running QA")
        plan_path = ROOT / "hgb_plan.json"
        plan, plan_sha = read(plan_path), sha(plan_path)
        audit.check("separate_HGB_output_folder", (ROOT / plan["output_dir"]).resolve() == OUT.resolve())
        preserved = read(OUT / "baseline_preservation.json")
        audit.check("preservation_manifest_count", len(preserved) == plan["preservation"]["artifacts"] and len(preserved) >= 832)
        for name, expected in preserved.items():
            audit.check("preserved_" + name, sha(ROOT / name) == expected)
        archived = read(ROOT / plan["preservation"]["archive"] / "experiment_history.json")
        audit.check("first_sixteen_history_records_exact", len(archived["runs"]) == 16 and history["runs"][:16] == archived["runs"])
        audit.check("seventeen_unique_history_ids", len({record["id"] for record in history["runs"]}) == 17)
        source = plan["dataset"]
        for path_key, hash_key in [("states", "states_sha256"), ("events", "events_sha256"),
                                   ("feature_manifest", "feature_manifest_sha256"), ("zones_file", "zones_sha256")]:
            audit.check("source_SHA_" + path_key, sha(ROOT / source[path_key]) == source[hash_key])
        audit.check("prior_tuning_plan_frozen", sha(ROOT / "tuning_plan.json") == plan["source_tuning_plan_sha256"])
        features = list(TACTICAL_FEATURES)
        audit.check("same_fixed136_predictors", features == plan["features"] and len(features) == 136
                    and not ({"ct_win", "steamid", "name", "split", "tick", "round", "cohort", "demo_sha256"} & set(features)))
        states = pd.read_parquet(ROOT / source["states"])
        train = states.loc[states.split.eq("train")].reset_index(drop=True)
        monitoring9 = states.loc[states.split.eq("test")].reset_index(drop=True)
        reused5 = states.loc[states.split.eq("holdout")].reset_index(drop=True)
        audit.check("same_seventy_demos_56_9_5", [frame.demo_sha256.nunique() for frame in [train, monitoring9, reused5]] == [56, 9, 5]
                    and [len(frame) for frame in [train, monitoring9, reused5]] == [22808, 3948, 2334])
        all_groups = [set(frame.demo_sha256) for frame in [train, monitoring9, reused5]]
        audit.check("roles_disjoint_whole_demo", all(all_groups[a].isdisjoint(all_groups[b]) for a in range(3) for b in range(a + 1, 3))
                    and states.groupby("demo_sha256").split.nunique().eq(1).all())
        audit.check("no_filename_hash_aliases", states.groupby("demo_sha256").demo_filename.nunique().eq(1).all()
                    and states.groupby("demo_filename").demo_sha256.nunique().eq(1).all())
        audit.check("finite_training_predictors", np.isfinite(train[features].to_numpy(dtype=float)).all())
        audit.check("accuracy_primary_threshold_fixed", plan["evaluation"]["threshold"] == .5
                    and "accuracy" in plan["evaluation"]["primary"] and plan["evaluation"]["secondary"] == "round_weighted_brier"
                    and plan["evaluation"]["folds"] == 5 and not plan["evaluation"]["monitoring_used_for_selection"])
        protocol, selection, complete = [read(OUT / name) for name in ["protocol.json", "selection.json", "training_complete.json"]]
        expected_hashes = {"dataset_sha256": source["states_sha256"], "events_sha256": source["events_sha256"],
                           "feature_manifest_sha256": source["feature_manifest_sha256"], "zones_sha256": source["zones_sha256"]}
        audit.check("protocol_selection_training_use_frozen_plan_and_sources", all(record["plan_sha256"] == plan_sha
                    and all(record[key] == expected for key, expected in expected_hashes.items()) for record in [protocol, selection, complete]))
        audit.check("selection_has_no_monitoring_access", not selection["test_used_for_selection"] and not selection["monitoring_used_for_selection"]
                    and not protocol["monitoring_inference_performed"] and not complete["monitoring_inference_performed"]
                    and set(protocol["train_demo_sha256"]) == set(train.demo_sha256)
                    and set(protocol["test_demo_sha256"]) == set(monitoring9.demo_sha256)
                    and set(protocol["reserved_holdout"]["demo_sha256"]) == set(reused5.demo_sha256))
        audit.check("protocol_native_train_only_preprocessing", protocol["training"]["scaler"] is False
                    and protocol["training"]["imputer"] is False and protocol["training"]["early_stopping"] is False
                    and protocol["features"] == features and protocol["candidates"] == plan["candidates"])
        for name, expected in complete["artifacts"].items():
            audit.check("frozen_selected_" + name, sha(OUT / name) == expected)
        winner = audit_cv(audit, plan, train, selection, complete, features)
        bundle = joblib.load(OUT / "position_model.joblib")
        audit.check("final_bundle_metadata_exact", bundle["features"] == features and bundle["selected_candidate"] == winner
                    and bundle["selected_parameters"] == selection["selected_parameters"] and bundle["plan_sha256"] == plan_sha
                    and all(bundle[key] == expected for key, expected in expected_hashes.items()))
        audit_model(audit, "final_model", bundle["model"], selection["selected_parameters"], train, features, expected_binner(train, features))
        frozen, evaluation, report = [read(OUT / name) for name in
            ["monitoring_frozen_models.json", "monitoring_evaluation.json", "position_model_metrics.json"]]
        audit.check("selected_HGB_frozen_before_monitoring", frozen["selected_hgb_frozen_before_monitoring"]
                    and frozen["baseline_predictions_reused"] and frozen["threshold"] == .5 and frozen["plan_sha256"] == plan_sha)
        required = {path.relative_to(ROOT).as_posix() for path in [plan_path, OUT / "position_model.joblib",
                    OUT / "training_complete.json", OUT / "selection.json", OUT / "protocol.json", OUT / "validation_predictions.parquet"]}
        audit.check("pre_monitoring_manifest_includes_selected_choice_and_model", required <= set(frozen["artifacts"]))
        for name, expected in frozen["artifacts"].items():
            audit.check("monitoring_freeze_" + name, sha(ROOT / name) == expected)
        audit.check("evaluation_is_reused_monitoring_not_fresh", evaluation["previously_evaluated"] and not evaluation["fresh_holdout"]
                    and evaluation["holdout_reused"] and not evaluation["monitoring_used_for_selection"]
                    and evaluation["baseline_predictions_reused"] and evaluation["threshold"] == .5
                    and evaluation["plan_sha256"] == plan_sha and evaluation["frozen_artifacts"] == frozen["artifacts"])
        audit.check("full_report_records_frozen_choice", report["selected_candidate"] == winner
                    and report["selected_parameters"] == selection["selected_parameters"] and report["training"] == complete["training"]
                    and report["holdout_reused"] and not report["evaluation"]["monitoring_used_for_selection"])
        old_folder = OUT.parent / "tuning"
        saved_hgb = {}
        baseline_keys = [f"{experiment}/{family}" for experiment in ("baseline", "tuned") for family in ("classic", "gru", "mlp")]
        for label, filename, frame, records in [("monitoring9", "monitoring9_predictions.parquet", monitoring9, evaluation["monitoring9_models"]),
                                                ("reused5", "monitoring_predictions.parquet", reused5, evaluation["models"])]:
            previous, current = pd.read_parquet(old_folder / filename), pd.read_parquet(OUT / filename)
            audit.check(label + "_exact_seven_comparison_models", set(records) == {*baseline_keys, "hgb"}
                        and len(current) == 7 * len(frame))
            for key in baseline_keys:
                experiment, family = key.split("/")
                left = current.loc[current.experiment.eq(experiment) & current.family.eq(family)].reset_index(drop=True)
                right = previous.loc[previous.experiment.eq(experiment) & previous.family.eq(family)].reset_index(drop=True)
                pd.testing.assert_frame_equal(left[list(right.columns)], right, check_exact=True)
                audit.check(label + "_previous_vector_exact_" + key, True)
                audit.rows(label + "_previous_keys_" + key, left, frame)
                audit.probabilities(label + "_previous_probabilities_" + key, left.ct_probability, len(frame))
                audit.metric_values(label + "_previous_metrics_recomputed_" + key, detailed_scores(frame, left.ct_probability), records[key])
            selected = current.loc[current.experiment.eq("hgb") & current.family.eq("hgb")].reset_index(drop=True)
            audit.rows(label + "_HGB_keys_labels_roles", selected, frame)
            audit.probabilities(label + "_HGB_probabilities", selected.ct_probability, len(frame))
            audit.metric_values(label + "_HGB_metrics_recomputed", detailed_scores(frame, selected.ct_probability), records["hgb"])
            saved_hgb[label] = selected
            original_prediction = pd.read_parquet(OUT / ("test_predictions.parquet" if label == "monitoring9" else "reused5_predictions.parquet"))
            audit.rows(label + "_standalone_HGB_keys", original_prediction, frame)
            audit.check(label + "_standalone_HGB_vector_exact", np.array_equal(selected.ct_probability, original_prediction.ct_probability))
            for key in baseline_keys:
                expected = {"accuracy_change_pp": 100 * (records["hgb"]["accuracy"] - records[key]["accuracy"]),
                            "brier_change": records["hgb"]["brier"] - records[key]["brier"]}
                audit.metric_values(label + "_comparison_delta_" + key, expected, evaluation["comparison"][label][key])
        audit.metric_values("full_report_monitoring9_metrics", detailed_scores(monitoring9, saved_hgb["monitoring9"].ct_probability), report["models"]["С позициями"])
        audit.metric_values("full_report_reused5_metrics", detailed_scores(reused5, saved_hgb["reused5"].ct_probability), report["reused5_metrics"])
        # The sole classifier prediction in this audit is the selected HGB on9.
        # The five-demo metrics above are from stored probabilities only.
        probability = bundle["model"].predict_proba(monitoring9[features])[:, list(bundle["model"].classes_).index(1)]
        audit.check("reloaded_selected_HGB_monitoring9_probabilities_bit_exact", np.array_equal(probability, saved_hgb["monitoring9"].ct_probability.to_numpy()))
        seventeenth = history["runs"][16]
        audit.check("history_seventeenth_HGB_source_and_values_exact", seventeenth["source_file"] == (OUT / "position_model_metrics.json").relative_to(ROOT).as_posix()
                    and seventeenth["source_sha256"] == sha(OUT / "position_model_metrics.json")
                    and seventeenth["accuracy"] == report["models"]["С позициями"]["accuracy"]
                    and seventeenth["brier"] == report["models"]["С позициями"]["brier"]
                    and seventeenth["dataset_sha256"] == expected_hashes["dataset_sha256"]
                    and seventeenth["selected_candidate"] == winner
                    and seventeenth["selected_parameters"] == selection["selected_parameters"]
                    and seventeenth["holdout_reused"] and seventeenth["feature_set"] == "tactical")
        audit.check("all_prior_artifacts_remain_preserved_after_QA", all(sha(ROOT / name) == expected for name, expected in preserved.items()))
        result.update(status="passed", prior_files_preserved=len(preserved), configs=18, cv_fits=90, final_fits=1,
                      features=136, history_runs=17, selected_candidate=winner, plan_sha256=plan_sha,
                      monitoring_used_for_selection=False, monitoring5_new_inference_performed=False,
                      monitoring9_reload_max_absolute_difference=float(np.max(np.abs(probability - saved_hgb["monitoring9"].ct_probability.to_numpy()))))
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["checks"] = audit.checks
        (OUT / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        result = verify()
    print(json.dumps({"status": result["status"], "checks": len(result["checks"])}, indent=2))
