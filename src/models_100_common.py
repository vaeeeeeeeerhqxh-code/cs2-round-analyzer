"""Shared immutable protocol and inference contract for the 100-demo release."""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from probability_calibration import calibration_bins
from tactical_features import TACTICAL_FEATURES
from train_position_model import evaluate, round_weights, snapshot_keys_sha256
from tuning_common import digest, read_json, write_json, METADATA
from project_paths import ROOT, project_file

STAGE = ROOT / "data/position_dataset_100"
OUT = STAGE / "models"
OLD = ROOT / "data/position_dataset_70"
FAMILIES = ("lr", "hgb", "mlp")
LABELS = {"lr": "Логистическая регрессия", "hgb": "HGB с регуляризацией", "mlp": "MLP"}
OLD_DIRS = {"lr": OLD / "tactical/tuning/classic", "hgb": OLD / "tactical/hgb_regularized", "mlp": OLD / "tactical/tuning/mlp"}
CALIBRATION_70 = OLD / "calibration"
COHORT_KEYS = ("control9", "control5", "fresh10")


def primary_artifacts(directory, family):
    return [directory / "model.keras", directory / "state_scaler.npz", directory / "feature_schema.json"] if family == "mlp" else [directory / "position_model.joblib"]


def old_primary_artifacts():
    files = []
    for family, directory in OLD_DIRS.items():
        files.extend(primary_artifacts(directory, family))
        files.append(directory / ("metrics.json" if family == "mlp" else "position_model_metrics.json"))
    files += [CALIBRATION_70 / name for name in ("position_model.joblib", "mapper.json", "selection.json", "comparison.json")]
    return files


def prepare_policy():
    """Predeclare model choices while technical data collection is still running."""
    OUT.mkdir(parents=True, exist_ok=True)
    parameters = {family: read_json(directory / "selection.json")["selected_parameters"] for family, directory in OLD_DIRS.items()}
    epochs = int(read_json(OLD_DIRS["mlp"] / "selection.json")["final_epochs"])
    policy = {"schema_version": 1, "parameters": parameters, "mlp_epochs": epochs,
              "features": list(TACTICAL_FEATURES), "threshold": .5, "train_demos": 76,
              "cohort_demos": {"control9": 9, "control5": 5, "fresh10": 10},
              "default_selection": "raw100 pooled trainOOF accuracy; ties within1e-12 use weightedBrier then lr,hgb,mlp",
              "mlp_validation_policy": "Fixed old final4epochs for every newfold/final; no new early stopping",
              "calibration_selection": "Nested trainOOF Brier reduction>=0.0005; weightedBrier/logloss nonworse; accuracy loss<=0.005; Brier better>=3/5folds",
              "source_selection": "Accepted source hashes are bound later after outcome-independent technical replacement/collection validation. No fresh prediction before full artifact freeze."}
    path = OUT / "policy.json"
    if path.exists():
        saved = read_json(path)
        if {key: saved[key] for key in policy} != policy:
            raise ValueError("The predeclared model policy changed")
        return saved
    policy["declared_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(path, policy)
    return policy


def prepare_protocol():
    """Bind the predeclared policy to final accepted data sources."""
    policy = prepare_policy()
    destination = OUT / "protocol.json"
    if destination.exists():
        protocol = read_json(destination)
        assert_protocol(protocol)
        return protocol
    ready_path = STAGE / "collection_summary.json"
    ready = read_json(ready_path) if ready_path.is_file() else {}
    if ready.get("status") != "collected_validated" or not ready.get("tactical_complete"):
        raise ValueError("Wait for fully validated collection before binding final source hashes")
    source = read_json(STAGE / "demo_sources.json")
    if (source["target_demo_count"], source["new_demo_count"], source["fresh_holdout_demo_count"]) != (100, 30, 10):
        raise ValueError("Expected the frozen 100-demo collection")
    parameters, epochs = policy["parameters"], policy["mlp_epochs"]
    prior = {}
    for path in OLD.rglob("*"):
        if path.is_file() and "position_cache" not in path.parts and path.suffix != ".xlsx":
            prior[path.relative_to(ROOT).as_posix()] = digest(path)
    protocol = {"schema_version": 1, "experiment": "three_models_100_fixed_parameters", "features": list(TACTICAL_FEATURES),
                "policy_sha256": digest(OUT / "policy.json"),
                "source_plan_sha256": digest(STAGE / "demo_sources.json"), "parameters": parameters,
                "mlp_epochs": int(epochs), "mlp_batch_size": 128, "folds": 5, "seed": 42,
                "threshold": .5, "dataset_demos": 100, "train_demos": 76,
                "cohorts": {"control9": 9, "control5": 5, "fresh10": 10},
                "new_tuning": False, "preprocessing": "fit only inside each corresponding training partition",
                "weights": "mean-one inverse states per round within fit partition",
                "mlp_policy": "The previously selected final epoch count is fixed for every new fold and final model. No validation early stopping.",
                "default_selection": "Among raw100 LR,HGB,MLP: pooled train OOF accuracy descending; ties within1e-12 use round-weighted Brier ascending, then lr,hgb,mlp.",
                "calibration": {"method": "fixed monotone sigmoid on LR logits", "outer_folds": 5, "inner_folds": 5,
                                "inner_seed_base": 9400, "selection": "same fixed training-only guards as70: Brier reduction>=0.0005, weightedBrier/logloss nonworse, accuracy loss<=0.005, Brier better>=3/5folds"},
                "fresh_policy": "Freeze all70+100raw/calibrated model artifacts before first fresh10 prediction. Evaluate once, never select or refit on controls/fresh.",
                "fresh_demo_sha256": sorted(item["expected_sha256"] for item in source["demos"] if item["cohort"] == "fresh_holdout_100"),
                "preserved_70_artifacts": prior, "history_runs_before": read_json(project_file(ROOT, "experiment_history.json"))["runs"],
                "limitations": ["Old hyperparameters and MLP epochs were selected historically on70-demo training OOF; transferred without new tuning.",
                                "OOF70 and OOF100 contain different training populations and are not a paired growth comparison.",
                                "Old9/5 controls were viewed repeatedly; only newly reserved10 are fresh at this evaluation.",
                                "Repeated states within rounds/matches are dependent; accuracy is over states, not independent matches."]}
    write_json(destination, protocol)
    return protocol


def assert_protocol(protocol):
    if digest(OUT / "policy.json") != protocol["policy_sha256"]:
        raise ValueError("The predeclared policy changed after source binding")
    if digest(STAGE / "demo_sources.json") != protocol["source_plan_sha256"]:
        raise ValueError("The frozen collection plan changed")
    if protocol["features"] != list(TACTICAL_FEATURES) or len(protocol["features"]) != 136:
        raise ValueError("The136-feature schema changed")
    if protocol["mlp_epochs"] != 4 or protocol["threshold"] != .5:
        raise ValueError("The predeclared epochs or threshold changed")


def assert_old_preserved(protocol):
    for relative, expected in protocol["preserved_70_artifacts"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError("Old artifact changed: " + relative)
    old_runs = protocol["history_runs_before"]
    if read_json(project_file(ROOT, "experiment_history.json"))["runs"][:len(old_runs)] != old_runs:
        raise ValueError("Existing history rows changed; only appending is permitted")


def partition_states(states):
    if states.duplicated(["demo_sha256", "tick"]).any():
        raise ValueError("Duplicate state keys")
    for key in ("demo_sha256", "demo_filename"):
        if states[key].isna().any() or not states.groupby(key).split.nunique().eq(1).all() or not states.groupby(key).cohort.nunique().eq(1).all():
            raise ValueError("Demo identity has mixed split/cohort roles")
    if (not states.groupby("demo_sha256").demo_filename.nunique().eq(1).all()
            or not states.groupby("demo_filename").demo_sha256.nunique().eq(1).all()):
        raise ValueError("Demo SHA and filename identities must be one-to-one")
    if not states.split.isin(["train", "test", "holdout"]).all():
        raise ValueError("Unknown split role")
    if not set(states.ct_win.unique()) <= {0, 1}:
        raise ValueError("Only binary CT targets are allowed")
    if not states.groupby(["demo_sha256", "round"]).ct_win.nunique().eq(1).all():
        raise ValueError("The winning side must be constant within a round")
    pieces = {"train": states[states.split.eq("train")].reset_index(drop=True),
              "control9": states[states.split.eq("test")].reset_index(drop=True),
              "control5": states[states.cohort.eq("fresh_holdout_70")].reset_index(drop=True),
              "fresh10": states[states.cohort.eq("fresh_holdout_100")].reset_index(drop=True)}
    expected = {"train": 76, "control9": 9, "control5": 5, "fresh10": 10}
    if any(frame.demo_sha256.nunique() != expected[name] for name, frame in pieces.items()):
        raise ValueError("Expected exactly76train/9oldtest/5oldholdout/10fresh")
    if len(states) != sum(map(len, pieces.values())):
        raise ValueError("Partitioned cohort rows do not cover the dataset exactly")
    for key in ("control5", "fresh10"):
        if not pieces[key].split.eq("holdout").all():
            raise ValueError("Holdout demo entered training")
    return pieces


def load_dataset(protocol):
    assert_protocol(protocol)
    summary = read_json(STAGE / "collection_summary.json")
    validation = read_json(STAGE / "tactical/validation.json")
    complete = read_json(STAGE / "data_validation.json")
    if summary.get("status") != "collected_validated" or not summary.get("tactical_complete"):
        raise ValueError("Collection including tactical features is not complete")
    if validation.get("status") != "passed" or not all(validation["checks"].values()) or not all(complete["complete_stage_checks"].values()):
        raise ValueError("Collection validation did not pass")
    source = STAGE / "tactical/position_states.parquet"
    manifest = read_json(STAGE / "tactical/feature_manifest.json")
    if digest(source) != manifest["states_sha256"] or manifest["states_sha256"] != validation["states_sha256"]:
        raise ValueError("Tactical dataset fingerprints disagree")
    if manifest["features"] != protocol["features"] or manifest["zones_sha256"] != digest(project_file(ROOT, "mirage_zones.json")):
        raise ValueError("Feature geometry/schema changed")
    states = pd.read_parquet(source)
    if not np.isfinite(states[protocol["features"]].to_numpy(float)).all():
        raise ValueError("All136features must be finite")
    old = pd.read_parquet(OLD / "tactical/position_states.parquet")
    pd.testing.assert_frame_equal(states.iloc[:len(old)].reset_index(drop=True), old, check_exact=True)
    pieces = partition_states(states)
    if sorted(pieces["fresh10"].demo_sha256.unique()) != protocol["fresh_demo_sha256"]:
        raise ValueError("Fresh group differs from the pre-decoding allowlist")
    return states, pieces


def make_splits(train, features):
    return list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(train[features], train.ct_win, train.demo_filename))


def metrics(frame, probability):
    result = evaluate(frame.ct_win, probability, round_weights(frame))
    result.update(demos=int(frame.demo_sha256.nunique()), rounds=len(frame[["demo_sha256", "round"]].drop_duplicates()),
                  calibration_bins=calibration_bins(frame.ct_win, probability))
    return result


def choose_default(scores):
    best = max(scores[name]["accuracy"] for name in FAMILIES)
    allowed = [name for name in FAMILIES if best - scores[name]["accuracy"] <= 1e-12]
    return min(allowed, key=lambda name: (scores[name]["round_weighted_brier"], FAMILIES.index(name)))


def predictor(directory, family):
    if family == "mlp":
        from state_mlp import StateMLPPredictor
        return StateMLPPredictor(directory).load().predict
    bundle = joblib.load(Path(directory) / "position_model.joblib")
    model, features = bundle["model"], bundle["features"]
    return lambda frame: model.predict_proba(frame[features])[:, list(model.classes_).index(1)]


def schema_and_scaler(frame, features, directory):
    values = frame[features].to_numpy(np.float32)
    mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = values.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1
    np.savez(directory / "state_scaler.npz", mean=mean, scale=scale)
    write_json(directory / "feature_schema.json", {"schema_version": 1, "features": features, "state_width": len(features),
                "feature_set": "tactical", "experiment": "fixed100"})
    return (values - mean) / scale


def cohort_fingerprint(frame):
    return {"states": len(frame), "demos": int(frame.demo_sha256.nunique()),
            "rounds": len(frame[["demo_sha256", "round"]].drop_duplicates()),
            "demo_sha256": sorted(frame.demo_sha256.unique()), "snapshot_keys_sha256": snapshot_keys_sha256(frame)}
