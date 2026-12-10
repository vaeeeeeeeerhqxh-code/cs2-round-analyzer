"""Audit the expanded dataset, grouped validation and preserved experiment history."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from equipment_features import ENRICHED_BASE_FEATURES, ENRICHED_POSITION_FEATURES
from event_gru_predictor import EventGRUPredictor
from event_tokenizer import EventTokenizer
from state_mlp import StateMLPPredictor
from verify_equipment_models import expected_scaler, expected_vocab
from verify_event_gru import read, sha, metrics

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/position_dataset_70"
BASE = ROOT / "data/position_dataset_50"
KEYS = ["demo_sha256", "round", "tick", "ct_win"]


def verify():
    checks, outcome = [], {"status": "failed"}
    def check(name, value):
        checks.append({"name": name, "passed": bool(value)})
        if not value:
            raise ValueError(name)
    def same_rows(name, observed, expected, columns=None):
        columns = list(expected.columns) if columns is None else columns
        order = [c for c in ["demo_sha256", "round", "tick", "steamid"] if c in columns]
        pd.testing.assert_frame_equal(observed[columns].sort_values(order).reset_index(drop=True),
                                      expected[columns].sort_values(order).reset_index(drop=True), check_exact=True)
        check(name, True)
    def same_metrics(name, actual, saved):
        check(name, all(actual[k] == saved[k] if k == "confusion_matrix" else abs(actual[k] - saved[k]) < 1e-10 for k in actual))
    try:
        for name, digest in read(DATA / "baseline_preservation.json").items():
            check("preserved_" + name, sha(ROOT / name) == digest)
        previous = read(ROOT / "data/history/before_position_70/experiment_history.json")["runs"]
        check("seven_original_history_results_exact", len(previous) == 7 and read(ROOT / "experiment_history.json")["runs"][:7] == previous)
        source = read(DATA / "demo_sources.json")
        catalogue = DATA / "source_candidates.json"
        check("source_catalogue_frozen", sha(catalogue) == source["candidate_catalogue_sha256"])
        check("twenty_new_sources_five_reserved", len(source["demos"]) == 20 and sum(item["split"] == "holdout" for item in source["demos"]) == 5)
        selected = sorted(source["demos"], key=lambda item: __import__("hashlib").sha256(str(item["match_id"]).encode()).hexdigest())
        check("holdout_fixed_by_match_id_hash", all(item["split"] == ("holdout" if i < 5 else "train") for i, item in enumerate(selected)))
        states = pd.read_parquet(DATA / "equipment/position_states.parquet")
        old = pd.read_parquet(BASE / "equipment/position_states.parquet")
        events = pd.read_parquet(DATA / "events/events.parquet")
        old_events = pd.read_parquet(BASE / "events/events.parquet")
        same_rows("all_old_equipment_states_exact", states[states.demo_sha256.isin(set(old.demo_sha256))], old)
        # Event order within a tick is meaningful and must remain unchanged.
        pd.testing.assert_frame_equal(events[events.demo_sha256.isin(set(old_events.demo_sha256))].reset_index(drop=True), old_events, check_exact=True)
        check("old_event_sequence_exact", True)
        train = states[states.split.eq("train")].reset_index(drop=True)
        test = states[states.split.eq("test")].reset_index(drop=True)
        holdout = states[states.split.eq("holdout")].reset_index(drop=True)
        same_rows("same_3948_monitoring_states", test, old[old.split.eq("test")])
        check("56_train_9_monitoring_5_reserved", [frame.demo_sha256.nunique() for frame in [train, test, holdout]] == [56, 9, 5])
        check("fresh_demos_absent_from_old50", set(holdout.demo_sha256).isdisjoint(set(old.demo_sha256)))
        for item in source["demos"]:
            group = states[states.demo_sha256.eq(item["expected_sha256"])]
            check("pinned_role_" + item["filename"], len(group) > 0 and group.split.eq(item["split"]).all() and group.cohort.eq(item["cohort"]).all())
        train_events = events[events.split.eq("train")]
        test_events = events[events.split.eq("test")]
        active_names, fresh_names = set(train.demo_filename), set(holdout.demo_filename)
        classic = read(DATA / "equipment/classic/position_model_metrics.json")
        for variant, filename, features in [("Без позиций", "position_baseline_model.joblib", ENRICHED_BASE_FEATURES),
                                             ("С позициями", "position_model.joblib", ENRICHED_POSITION_FEATURES)]:
            bundle = joblib.load(DATA / "equipment/classic" / filename)
            saved = classic["models"][variant]
            check("classic_schema_" + variant, bundle["features"] == list(features))
            p = bundle["model"].predict_proba(test[bundle["features"]])[:, list(bundle["model"].classes_).index(1)]
            same_metrics("classic_test_metrics_" + variant, metrics(test, p), saved)
            check("classic_CV_choice_" + variant, saved["algorithm"] == min(saved["validation_brier"], key=saved["validation_brier"].get))
            for algorithm, record in saved["validation"].items():
                seen = []
                for fold in record["folds"]:
                    fit, val = set(fold["train_demos"]), set(fold["validation_demos"])
                    seen.extend(val)
                    check(f"classic_{variant}_{algorithm}_{fold['fold']}_groups", fit.isdisjoint(val) and fit | val == active_names and (fit | val).isdisjoint(fresh_names | set(test.demo_filename)))
                check("classic_complete_group_CV_" + variant + algorithm, len(record["folds"]) == 5 and len(seen) == 56 and set(seen) == active_names)
        for family, directory, variant in [("GRU", "event_gru", "События + позиции"), ("MLP", "mlp", "С позициями")]:
            folder = DATA / "equipment" / directory
            report = read(folder / "metrics.json")
            protocol = read(folder / "protocol.json")
            previous_protocol = read(BASE / "equipment" / directory / "protocol.json")
            check(family + "_same_training_budget_as_50", protocol["training"] == previous_protocol["training"])
            architecture_key = "architecture" if family == "GRU" else "candidates"
            check(family + "_same_architectures_as_50", protocol[architecture_key] == previous_protocol[architecture_key])
            check(family + "_full_dataset_hash", report["dataset_sha256"] == protocol["dataset_sha256"] == sha(DATA / "equipment/position_states.parquet"))
            check(family + "_reserved_groups_excluded", set(protocol["train_demo_sha256"]) == set(train.demo_sha256)
                  and set(protocol["test_demo_sha256"]) == set(test.demo_sha256)
                  and set(protocol["reserved_holdout"]["demo_sha256"]) == set(holdout.demo_sha256)
                  and not protocol["reserved_holdout"]["used_for_training"] and not protocol["reserved_holdout"]["inference_performed"])
            predictor = EventGRUPredictor(folder).load() if family == "GRU" else StateMLPPredictor(folder).load()
            p = predictor.predict(test, test_events) if family == "GRU" else predictor.predict(test)
            stored = pd.read_parquet(folder / "test_predictions.parquet")
            same_rows(family + "_test_keys_labels", stored, test, KEYS)
            check(family + "_saved_probability_parity", np.allclose(p, stored.ct_probability, rtol=0, atol=1e-6))
            same_metrics(family + "_test_metrics", metrics(test, stored.ct_probability.to_numpy()), report["models"][variant])
            oof = pd.read_parquet(folder / "validation_predictions.parquet")
            same_rows(family + "_train_OOF_coverage", oof, train, KEYS)
            check(family + "_unique_OOF_rows", len(oof) == len(train) and not oof.duplicated(KEYS[:3]).any())
            candidates = {"GRU": report["models"][variant]["validation"]} if family == "GRU" else report["validation_candidates"]
            if family == "MLP":
                check("MLP_selected_by_train_CV", report["selected_candidate"] == min(candidates, key=lambda name: candidates[name]["round_weighted_brier"]))
            for name, candidate in candidates.items():
                candidate_dir = folder if family == "GRU" else folder / protocol["candidate_directories"][name]
                seen = []
                for fold in candidate["folds"]:
                    fit, val = set(fold["train_demos"]), set(fold["validation_demos"])
                    seen.extend(val)
                    prefix = f"{family}_{name}_{fold['fold']}"
                    check(prefix + "_groups", fit.isdisjoint(val) and fit | val == active_names and (fit | val).isdisjoint(fresh_names | set(test.demo_filename)))
                    fitting = train[train.demo_filename.isin(fit)]
                    fit_events = train_events[train_events.demo_filename.isin(fit)]
                    fold_dir = candidate_dir / f"fold_{fold['fold']}"
                    if family == "GRU":
                        tokenizer = EventTokenizer.load(fold_dir)
                        mean, scale = expected_scaler(fitting, fit_events, tokenizer.state_features, tokenizer.max_events)
                        check(prefix + "_train_only_scaler", np.array_equal(mean, tokenizer.state_mean) and np.array_equal(scale, tokenizer.state_scale))
                        for field in ["weapon", "grenade"]:
                            check(prefix + "_train_only_" + field, getattr(tokenizer, field) == expected_vocab(fit_events, field))
                    else:
                        x = fitting[ENRICHED_POSITION_FEATURES].to_numpy(np.float32)
                        mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
                        scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
                        scale[scale < 1e-6] = 1
                        with np.load(fold_dir / "state_scaler.npz", allow_pickle=False) as scaler:
                            check(prefix + "_train_only_scaler", np.array_equal(mean, scaler["mean"]) and np.array_equal(scale, scaler["scale"]))
                check(family + name + "_folds_cover_56_once", len(candidate["folds"]) == 5 and len(seen) == 56 and set(seen) == active_names)
            selected_folds = report["models"][variant]["validation"]["folds"]
            check(family + "_epochs_from_train_only", report["training"]["final_epochs"] == max(1, int(np.median([fold["best_epoch"] for fold in selected_folds]))) and not report["training"]["test_used_for_selection"])
        # Audit saved independent evaluation without doing another holdout inference.
        fresh_report = read(DATA / "equipment/holdout_evaluation.json")
        fresh_predictions = pd.read_parquet(DATA / "equipment/holdout_predictions.parquet")
        frozen = read(DATA / "equipment/holdout_frozen_models.json")
        for name, digest in frozen["artifacts"].items():
            check("frozen_before_fresh_inference_" + name, sha(ROOT / name) == digest)
        for key, saved in fresh_report["models"].items():
            stage, family = key.split("/")
            frame = fresh_predictions[fresh_predictions.stage.eq(int(stage)) & fresh_predictions.family.eq(family)].reset_index(drop=True)
            same_rows("fresh_keys_" + key, frame, holdout, KEYS)
            same_metrics("fresh_metrics_" + key, metrics(frame, frame.ct_probability.to_numpy()), saved)
        check("six_frozen_models_on_same_five_fresh_demos", len(fresh_report["models"]) == 6 and fresh_report["holdout_demos"] == 5 and not fresh_report["holdout_used_for_selection"])
        outcome.update(status="passed", train_demos=56, monitoring_demos=9, holdout_demos=5,
                       states=len(states), train_states=len(train), monitoring_states=len(test), holdout_states=len(holdout))
    except Exception as error:
        outcome["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        outcome["checks"] = checks
        (DATA / "verification.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return outcome


if __name__ == "__main__":
    report = verify()
    print(json.dumps({"status": report["status"], "checks": len(report["checks"]),
                      "train_states": report["train_states"], "holdout_states": report["holdout_states"]}, indent=2))
