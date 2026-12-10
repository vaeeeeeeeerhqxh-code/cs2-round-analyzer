"""Independently audit the preregistered train-only hyperparameter search."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from event_gru_predictor import EventGRUPredictor, state_input_width
from event_tokenizer import EventTokenizer
from state_mlp import StateMLPPredictor
from tactical_features import TACTICAL_FEATURES
from verify_equipment_models import expected_scaler, expected_vocab
from verify_event_gru import read, sha, metrics

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/position_dataset_70/tactical"
OUT = DATA / "tuning"
KEYS = ["demo_sha256", "round", "tick", "ct_win"]


def verify():
    checks, result = [], {"status": "failed"}
    def check(name, value):
        checks.append({"name": name, "passed": bool(value)})
        if not value:
            raise ValueError(name)
    def same_rows(name, actual, expected):
        pd.testing.assert_frame_equal(actual[KEYS].sort_values(KEYS[:3]).reset_index(drop=True),
                                      expected[KEYS].sort_values(KEYS[:3]).reset_index(drop=True), check_exact=True)
        check(name, True)
    def same_scores(name, actual, saved):
        check(name, all(actual[key] == saved[key] if key == "confusion_matrix" else abs(actual[key] - saved[key]) < 1e-10 for key in actual))
    try:
        for name, digest in read(OUT / "baseline_preservation.json").items():
            check("preserved_" + name, sha(ROOT / name) == digest)
        history = read(ROOT / "data/history/before_tuning/experiment_history.json")["runs"]
        check("thirteen_prior_history_runs_exact", len(history) == 13 and read(ROOT / "experiment_history.json")["runs"][:13] == history)
        plan = read(ROOT / "tuning_plan.json")
        source = plan["dataset"]
        for path_key, hash_key in [("states", "states_sha256"), ("events", "events_sha256"),
                                   ("feature_manifest", "feature_manifest_sha256"), ("zones_file", "zones_sha256")]:
            check("frozen_" + path_key, sha(ROOT / source[path_key]) == source[hash_key])
        check("declared_budget_12_3_6", [len(plan["families"][family]["candidates"]) for family in ["classic", "event_gru", "mlp"]] == [12, 3, 6]
              and plan["budget"]["cv_fits"] == 105 and plan["budget"]["final_fits"] == 3)
        check("accuracy_primary_fixed_threshold", plan["evaluation"]["primary"] == "accuracy"
              and plan["evaluation"]["secondary"] == "round_weighted_brier" and plan["evaluation"]["threshold"] == .5)
        states = pd.read_parquet(ROOT / source["states"])
        train = states[states.split.eq("train")].reset_index(drop=True)
        monitoring9 = states[states.split.eq("test")].reset_index(drop=True)
        monitoring5 = states[states.split.eq("holdout")].reset_index(drop=True)
        check("same_56_9_5_data", [frame.demo_sha256.nunique() for frame in [train, monitoring9, monitoring5]] == [56, 9, 5]
              and [len(frame) for frame in [train, monitoring9, monitoring5]] == [22808, 3948, 2334])
        events = pd.read_parquet(ROOT / source["events"])
        train_events = events[events.split.eq("train")]
        splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(train[TACTICAL_FEATURES], train.ct_win, train.demo_filename))
        expected = {}
        for fold, (fit, val) in enumerate(splits, 1):
            frame = train.iloc[fit]
            x64, x32 = frame[TACTICAL_FEATURES].to_numpy(float), frame[TACTICAL_FEATURES].to_numpy(np.float32)
            s64 = x64.std(axis=0); s64[s64 == 0] = 1
            s32 = x32.std(axis=0, dtype=np.float64).astype(np.float32); s32[s32 < 1e-6] = 1
            fe = train_events[train_events.demo_sha256.isin(set(frame.demo_sha256))]
            g_mean, g_scale = expected_scaler(frame, fe, list(TACTICAL_FEATURES), 256)
            expected[fold] = {"fit": fit, "val": val, "mean64": x64.mean(axis=0), "scale64": s64,
                "median": np.median(x64, axis=0), "mean32": x32.mean(axis=0, dtype=np.float64).astype(np.float32),
                "scale32": s32, "gru_mean": g_mean, "gru_scale": g_scale,
                "weapon": expected_vocab(fe, "weapon"), "grenade": expected_vocab(fe, "grenade")}
        for family, variant, report_name in [("classic", "С позициями", "position_model_metrics.json"),
                                              ("event_gru", "События + позиции", "metrics.json"),
                                              ("mlp", "С позициями", "metrics.json")]:
            folder = OUT / family
            protocol, selection, complete = [read(folder / name) for name in ["protocol.json", "selection.json", "training_complete.json"]]
            check(family + "_plan_and_data_frozen", all(record["plan_sha256"] == sha(ROOT / "tuning_plan.json")
                  and record["dataset_sha256"] == source["states_sha256"] for record in [protocol, selection, complete]))
            check(family + "_only_training_selection", not selection["test_used_for_selection"]
                  and not selection["monitoring_used_for_selection"] and not complete["monitoring_inference_performed"]
                  and set(protocol["train_demo_sha256"]) == set(train.demo_sha256)
                  and set(protocol["test_demo_sha256"]) == set(monitoring9.demo_sha256)
                  and set(protocol["reserved_holdout"]["demo_sha256"]) == set(monitoring5.demo_sha256))
            candidates = selection["validation_candidates"]
            order = [config["id"] for config in plan["families"][family]["candidates"]]
            check(family + "_exact_preregistered_candidates", list(candidates) == order and protocol["candidates"] == plan["families"][family]["candidates"])
            for config in plan["families"][family]["candidates"]:
                name, candidate = config["id"], candidates[config["id"]]
                candidate_dir = folder / "candidates" / name
                check(name + "_parameters_match_plan", candidate["parameters"] == {key: value for key, value in config.items() if key != "id"})
                oof = pd.read_parquet(candidate_dir / "validation_predictions.parquet")
                same_rows(name + "_OOF_keys_labels", oof, train)
                check(name + "_OOF_unique_all_training_rows", len(oof) == len(train) and not oof.duplicated(KEYS[:3]).any()
                      and np.array_equal(oof.row_index, np.arange(len(train))))
                same_scores(name + "_pooled_metrics", metrics(train, oof.ct_probability.to_numpy()), candidate)
                check(name + "_five_folds", len(candidate["folds"]) == 5)
                for fold in candidate["folds"]:
                    index = fold["fold"]; values = expected[index]; fit, val = values["fit"], values["val"]
                    prefix = f"{name}_fold{index}"
                    if family == "event_gru":
                        fit_names, val_names = set(train.iloc[fit].demo_sha256), set(train.iloc[val].demo_sha256)
                        check(prefix + "_whole_demo_groups", set(fold["fit_tokenizer_train_demos"]) == fit_names and set(fold["validation_demos"]) == val_names and fit_names.isdisjoint(val_names))
                    else:
                        check(prefix + "_whole_demo_groups", set(fold["train_demos"]) == set(train.iloc[fit].demo_filename)
                              and set(fold["validation_demos"]) == set(train.iloc[val].demo_filename))
                    fold_dir = candidate_dir / f"fold_{index}"
                    # GRU adds fold only when embedding the history in selection;
                    # LR/MLP already store it in the per-fold JSON itself.
                    history = read(fold_dir / "history.json")
                    check(prefix + "_history_matches_selection", fold == {"fold": index, **history})
                    prediction = pd.read_parquet(fold_dir / "validation_predictions.parquet")
                    same_rows(prefix + "_prediction_keys", prediction, train.iloc[val])
                    check(prefix + "_OOF_alignment", np.array_equal(prediction.row_index, val) and np.array_equal(prediction.ct_probability, oof.iloc[val].ct_probability))
                    with np.load(fold_dir / "state_scaler.npz", allow_pickle=False) as saved:
                        if family == "classic":
                            valid = np.allclose(saved["mean"], values["mean64"], atol=1e-9) and np.allclose(saved["scale"], values["scale64"], atol=1e-9) and np.allclose(saved["imputer"], values["median"], atol=1e-9)
                        else:
                            kind = "gru" if family == "event_gru" else ""
                            mean, scale = (values["gru_mean"], values["gru_scale"]) if kind else (values["mean32"], values["scale32"])
                            valid = np.array_equal(saved["mean"], mean) and np.array_equal(saved["scale"], scale)
                    check(prefix + "_scaler_train_only", valid)
                    if family == "event_gru":
                        tokenizer = EventTokenizer.load(fold_dir)
                        check(prefix + "_vocab_train_only", tokenizer.weapon == values["weapon"] and tokenizer.grenade == values["grenade"])
                        for name_in_fold, digest in fold["artifacts"].items():
                            check(prefix + "_artifact_" + name_in_fold, sha(fold_dir / name_in_fold) == digest)
                    if family != "classic":
                        best_accuracy, best_brier, best_epoch, stale = -float("inf"), float("inf"), 0, 0
                        settings = plan["training"][family]
                        check(prefix + "_epoch_numbers", [entry["epoch"] for entry in fold["epochs"]] == list(range(1, len(fold["epochs"]) + 1)))
                        for entry in fold["epochs"]:
                            check(prefix + f"_epoch{entry['epoch']}_before_early_stop", stale < settings["patience"])
                            accuracy, brier = entry["validation_accuracy"], entry["validation_round_weighted_brier"]
                            improved = accuracy > best_accuracy + 1e-12 or (abs(accuracy - best_accuracy) <= 1e-12 and brier < best_brier - 1e-6)
                            if improved: best_accuracy, best_brier, best_epoch, stale = accuracy, brier, entry["epoch"], 0
                            else: stale += 1
                        check(prefix + "_epoch_choice_train_accuracy", best_epoch == fold["best_epoch"] and best_accuracy == fold["best_accuracy"]
                              and best_brier == fold["best_round_weighted_brier"] and len(fold["epochs"]) <= settings["max_epochs"]
                              and (len(fold["epochs"]) == settings["max_epochs"] or stale == settings["patience"]))
            max_accuracy = max(record["accuracy"] for record in candidates.values())
            eligible = [name for name in order if max_accuracy - candidates[name]["accuracy"] <= 1e-12]
            chosen = min(eligible, key=lambda name: (candidates[name]["round_weighted_brier"], order.index(name)))
            check(family + "_winner_accuracy_Brier_order", chosen == selection["selected_candidate"] == complete["selected_candidate"])
            for name, digest in complete["artifacts"].items():
                check(family + "_frozen_final_" + name, sha(folder / name) == digest)
            if family != "classic":
                epochs = max(1, int(np.median([fold["best_epoch"] for fold in candidates[chosen]["folds"]])))
                check(family + "_final_epochs_from_selected_CV", epochs == selection["final_epochs"] == complete["training"]["final_epochs"])
            report = read(folder / report_name)
            check(family + "_report_has_selected_parameters", report["selected_parameters"] == selection["selected_parameters"] and report["holdout_reused"])
            if family == "classic":
                bundle = joblib.load(folder / "position_model.joblib")
                classifier = bundle["model"].named_steps["classifier"]
                check("final_LR_parameters", classifier.C == selection["selected_parameters"]["C"] and classifier.class_weight == selection["selected_parameters"]["class_weight"] and bundle["features"] == list(TACTICAL_FEATURES))
                probability = bundle["model"].predict_proba(monitoring9[bundle["features"]])[:, list(bundle["model"].classes_).index(1)]
            elif family == "event_gru":
                predictor = EventGRUPredictor(folder).load()
                selected = selection["selected_parameters"]
                check("final_GRU_parameters", state_input_width(predictor.model) == 138 and predictor.model.get_layer("event_memory").units == selected["units"]
                      and predictor.model.get_layer("memory_dropout").rate == selected["dropout"])
                probability = predictor.predict(monitoring9, events[events.split.eq("test")])
            else:
                predictor = StateMLPPredictor(folder).load()
                widths = [layer.units for layer in predictor.model.layers if layer.name.startswith("hidden_")]
                check("final_MLP_parameters", predictor.features == list(TACTICAL_FEATURES) and widths == selection["selected_parameters"]["widths"]
                      and predictor.model.get_layer("state_dropout").rate == selection["selected_parameters"]["dropout"])
                probability = predictor.predict(monitoring9)
            prediction = pd.read_parquet(folder / "test_predictions.parquet")
            same_rows(family + "_monitoring9_keys", prediction, monitoring9)
            check(family + "_reloaded_probability_parity", np.allclose(probability, prediction.ct_probability, atol=1e-6, rtol=0))
            same_scores(family + "_monitoring9_scores", metrics(prediction, prediction.ct_probability.to_numpy()), report["models"][variant])
        frozen = read(OUT / "monitoring_frozen_models.json")
        check("all_three_frozen_before_any_monitoring", frozen["all_three_choices_frozen"] and frozen["baseline_predictions_reused"] and frozen["threshold"] == .5)
        for name, digest in frozen["artifacts"].items():
            check("monitoring_freeze_" + name, sha(ROOT / name) == digest)
        final = read(OUT / "monitoring_evaluation.json")
        check("reused_monitoring_not_fresh", final["previously_evaluated"] and not final["fresh_holdout"] and not final["monitoring_used_for_selection"])
        for section, filename, frame, records in [("monitoring9", "monitoring9_predictions.parquet", monitoring9, final["monitoring9_models"]),
                                                  ("reused5", "monitoring_predictions.parquet", monitoring5, final["models"])]:
            saved = pd.read_parquet(OUT / filename)
            for name, record in records.items():
                experiment, family = name.split("/")
                subset = saved[saved.experiment.eq(experiment) & saved.family.eq(family)].reset_index(drop=True)
                same_rows(section + "_keys_" + name, subset, frame)
                same_scores(section + "_metrics_" + name, metrics(subset, subset.ct_probability.to_numpy()), record)
        result.update(status="passed", prior_files_preserved=403, configs=21, cv_fits=105, monitoring_used_for_selection=False)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["checks"] = checks
        (OUT / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    outcome = verify()
    print(json.dumps({"status": outcome["status"], "checks": len(outcome["checks"]), "configs": outcome["configs"]}, indent=2))
