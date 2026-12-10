"""Audit the fixed zones/C4 experiment without tuning on monitoring outcomes."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from event_gru_predictor import EventGRUPredictor, state_input_width
from event_tokenizer import EventTokenizer
from state_mlp import StateMLPPredictor
from tactical_features import TACTICAL_FEATURES, TACTICAL_EXTRA_FEATURES, ZONE_NAMES, load_zones, zones_sha256
from verify_equipment_models import expected_scaler, expected_vocab
from verify_event_gru import read, sha, metrics

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / "data/position_dataset_70"
OUT = STAGE / "tactical"
KEYS = ["demo_sha256", "round", "tick", "ct_win"]


def verify():
    checks, result = [], {"status": "failed"}
    def check(name, value):
        checks.append({"name": name, "passed": bool(value)})
        if not value:
            raise ValueError(name)
    def same_rows(name, actual, expected, columns):
        pd.testing.assert_frame_equal(actual[columns].sort_values(KEYS[:3]).reset_index(drop=True),
                                      expected[columns].sort_values(KEYS[:3]).reset_index(drop=True), check_exact=True)
        check(name, True)
    def same_scores(name, actual, saved):
        check(name, all(actual[k] == saved[k] if k == "confusion_matrix"
                        else abs(actual[k] - saved[k]) < 1e-10 for k in actual))
    def scaler_matches(path, frame, features):
        x = frame[features].to_numpy(np.float32)
        mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale < 1e-6] = 1
        with np.load(path, allow_pickle=False) as saved:
            return np.array_equal(mean, saved["mean"]) and np.array_equal(scale, saved["scale"])
    try:
        for name, digest in read(OUT / "baseline_preservation.json").items():
            check("preserved_" + name, sha(ROOT / name) == digest)
        old_history = read(ROOT / "data/history/before_tactical/experiment_history.json")["runs"]
        check("ten_prior_history_runs_exact", len(old_history) == 10 and read(ROOT / "experiment_history.json")["runs"][:10] == old_history)
        states = pd.read_parquet(OUT / "position_states.parquet")
        old = pd.read_parquet(STAGE / "equipment/position_states.parquet")
        pd.testing.assert_frame_equal(states[old.columns], old, check_exact=True)
        check("all_old_features_metadata_order_dtypes_exact", True)
        check("fixed_136_predictors_143_columns", states.shape == (29090, 143) and len(TACTICAL_FEATURES) == 136
              and not states[TACTICAL_FEATURES].isna().any().any() and np.isfinite(states[TACTICAL_FEATURES].to_numpy(float)).all())
        manifest = read(OUT / "feature_manifest.json")
        check("frozen_zone_geometry", zones_sha256() == manifest["zones_sha256"] and load_zones()["schema_version"] == 1)
        check("feature_artifact_hash", sha(OUT / "position_states.parquet") == manifest["states_sha256"])
        check("dataset_causal_checks_passed", read(OUT / "data_validation.json")["status"] == "passed")
        check("C4_plant_flag_native_parity", states.c4_planted.eq(states.bomb_planted).all())
        check("C4_carrier_zone_onehot_matches_observation", states[[f"c4_carrier_zone_{z}" for z in ZONE_NAMES]].sum(axis=1).eq(states.c4_carried).all())
        for side in ["ct", "t"]:
            check(side + "_zone_partition", states[[f"{side}_tactical_zone_{z}" for z in ZONE_NAMES]].sum(axis=1).eq(states[f"{side}_alive"]).all())
        train = states[states.split.eq("train")].reset_index(drop=True)
        test = states[states.split.eq("test")].reset_index(drop=True)
        extra = states[states.split.eq("holdout")].reset_index(drop=True)
        check("same_56_9_5_groups", [x.demo_sha256.nunique() for x in [train, test, extra]] == [56, 9, 5]
              and [len(x) for x in [train, test, extra]] == [22808, 3948, 2334])
        events = pd.read_parquet(STAGE / "events/events.parquet")
        train_events, test_events = events[events.split.eq("train")], events[events.split.eq("test")]
        allowed, blocked = set(train.demo_filename), set(test.demo_filename) | set(extra.demo_filename)
        for family, directory, filename, variant in [("LR", "classic", "position_model_metrics.json", "С позициями"),
                                                   ("GRU", "event_gru", "metrics.json", "События + позиции"),
                                                   ("MLP", "mlp", "metrics.json", "С позициями")]:
            folder = OUT / directory
            report, protocol = read(folder / filename), read(folder / "protocol.json")
            check(family + "_same_frozen_data_geometry", report["dataset_sha256"] == manifest["states_sha256"]
                  and report["zones_sha256"] == protocol["zones_sha256"] == manifest["zones_sha256"])
            check(family + "_monitoring_excluded_from_fit", set(protocol["train_demo_sha256"]) == set(train.demo_sha256)
                  and set(protocol["test_demo_sha256"]) == set(test.demo_sha256)
                  and set(protocol["reserved_holdout"]["demo_sha256"]) == set(extra.demo_sha256)
                  and report["holdout_reused"])
            if family == "LR":
                bundle = joblib.load(folder / "position_model.joblib")
                check("LR_fixed_C1_136_features", bundle["features"] == list(TACTICAL_FEATURES)
                      and bundle["model"].named_steps["classifier"].C == 1)
                p = bundle["model"].predict_proba(test[bundle["features"]])[:, list(bundle["model"].classes_).index(1)]
                ablation = read(folder / "validation_ablations.json")
                candidates = ablation["ablations"]
                check("LR_combined_fixed_before_monitoring", ablation["final_ablation"] == protocol["final_ablation"] == "zones_and_c4"
                      and not ablation["test_used_for_selection"] and not ablation["partial_feature_sets_tested_on_monitoring"])
                before = read(STAGE / "equipment/classic/position_model_metrics.json")["models"][variant]["validation_brier"][report["models"][variant]["algorithm"]]
                check("LR_74_feature_CV_reproduces_baseline", abs(candidates["equipment_74"]["round_weighted_brier"] - before) < 1e-9)
            elif family == "GRU":
                predictor = EventGRUPredictor(folder).load()
                check("GRU_136_plus_2_state", predictor.tokenizer.state_features == list(TACTICAL_FEATURES)
                      and state_input_width(predictor.model) == 138)
                p = predictor.predict(test, test_events)
                previous = read(STAGE / "equipment/event_gru/protocol.json")
                check("GRU_same_architecture_training_budget", protocol["architecture"] == previous["architecture"]
                      and protocol["training"] == previous["training"])
                candidates = {"combined": report["models"][variant]["validation"]}
            else:
                predictor = StateMLPPredictor(folder).load()
                check("MLP_136_input", predictor.features == list(TACTICAL_FEATURES) and predictor.model.input_shape[-1] == 136)
                p = predictor.predict(test)
                previous = read(STAGE / "equipment/mlp/protocol.json")
                check("MLP_same_architectures_training_budget", protocol["candidates"] == previous["candidates"]
                      and protocol["training"] == previous["training"])
                check("MLP_final_scaler_train_only", scaler_matches(folder / "state_scaler.npz", train, list(TACTICAL_FEATURES)))
                candidates = report["validation_candidates"]
                check("MLP_selection_train_only", report["selected_candidate"] == min(candidates, key=lambda name: candidates[name]["round_weighted_brier"]))
            stored = pd.read_parquet(folder / "test_predictions.parquet")
            same_rows(family + "_same_monitoring_keys_labels", stored, test, KEYS)
            check(family + "_saved_3948_probability_parity", np.allclose(p, stored.ct_probability, atol=1e-6, rtol=0))
            same_scores(family + "_monitoring_metrics_recomputed", metrics(test, stored.ct_probability.to_numpy()), report["models"][variant])
            for name, candidate in candidates.items():
                seen = []
                for fold in candidate["folds"]:
                    fit, val = set(fold["train_demos"]), set(fold["validation_demos"])
                    seen.extend(val)
                    prefix = f"{family}_{name}_{fold['fold']}"
                    check(prefix + "_whole_training_groups", fit.isdisjoint(val) and fit | val == allowed and (fit | val).isdisjoint(blocked))
                    fitting = train[train.demo_filename.isin(fit)]
                    if family == "GRU":
                        token = EventTokenizer.load(folder / f"fold_{fold['fold']}")
                        fit_events = train_events[train_events.demo_filename.isin(fit)]
                        mean, scale = expected_scaler(fitting, fit_events, token.state_features, token.max_events)
                        check(prefix + "_scaler_train_only", np.array_equal(mean, token.state_mean) and np.array_equal(scale, token.state_scale))
                        for field in ["weapon", "grenade"]:
                            check(prefix + "_vocabulary_train_only_" + field, getattr(token, field) == expected_vocab(fit_events, field))
                    elif family == "MLP":
                        check(prefix + "_scaler_train_only", scaler_matches(folder / protocol["candidate_directories"][name] / f"fold_{fold['fold']}/state_scaler.npz", fitting, list(TACTICAL_FEATURES)))
                    else:
                        x = fitting[candidate["features"]].to_numpy(float)
                        scale = x.std(axis=0)
                        scale[scale == 0] = 1
                        with np.load(folder / f"cv/{name}/fold_{fold['fold']}_scaler.npz", allow_pickle=False) as saved:
                            check(prefix + "_scaler_imputer_train_only", np.allclose(saved["mean"], x.mean(axis=0), atol=1e-9)
                                  and np.allclose(saved["scale"], scale, atol=1e-9) and np.allclose(saved["imputer"], np.median(x, axis=0), atol=1e-9))
                check(family + name + "_fivefold_once_per_demo", len(candidate["folds"]) == 5 and len(seen) == 56 and set(seen) == allowed)
            if family != "LR":
                folds = report["models"][variant]["validation"]["folds"]
                check(family + "_epochs_from_train_only", report["training"]["final_epochs"] == max(1, int(np.median([f["best_epoch"] for f in folds])))
                      and not report["training"]["test_used_for_selection"])
        evaluation = read(OUT / "monitoring_evaluation.json")
        predictions = pd.read_parquet(OUT / "monitoring_predictions.parquet")
        for name, digest in read(OUT / "monitoring_frozen_models.json")["artifacts"].items():
            check("frozen_before_reused_5_" + name, sha(ROOT / name) == digest)
        check("five_demos_honestly_reused", evaluation["holdout_reused"] and evaluation["previously_evaluated"] and not evaluation["fresh_holdout"]
              and not evaluation["monitoring_used_for_selection"] and evaluation["threshold"] == .5)
        for key, saved in evaluation["models"].items():
            experiment, family = key.split("/")
            frame = predictions[predictions.experiment.eq(experiment) & predictions.family.eq(family)].reset_index(drop=True)
            same_rows("same_reused5_keys_" + key, frame, extra, KEYS)
            same_scores("reused5_metrics_" + key, metrics(frame, frame.ct_probability.to_numpy()), saved)
        result.update(status="passed", states=29090, features=136, old_files_preserved=278,
                      monitoring_demos=9, additional_reused_demos=5)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["checks"] = checks
        (OUT / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    report = verify()
    print(json.dumps({"status": report["status"], "checks": len(report["checks"]), "features": report["features"]}, indent=2))
