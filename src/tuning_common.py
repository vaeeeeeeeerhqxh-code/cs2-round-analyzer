"""Shared frozen-data and train-only selection contract for tactical tuning."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from tactical_features import TACTICAL_FEATURES
from train_position_model import evaluate, round_weights, snapshot_keys_sha256, split_stage_states
from project_paths import ROOT, project_file

DEFAULT_PLAN = project_file(ROOT, "tuning_plan.json")
METADATA = ["demo_filename", "demo_sha256", "split", "cohort", "round", "tick", "ct_win"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


@dataclass
class TuningContext:
    plan: dict
    plan_path: Path
    plan_sha256: str
    states_path: Path
    events_path: Path
    manifest_path: Path
    zones_path: Path
    output_root: Path
    features: list
    train: pd.DataFrame
    counts: dict
    reserved: dict
    hashes: dict
    test_demo_sha256: list
    test_keys_sha256: str
    all_keys_sha256: str

    def directory(self, family):
        if family not in ("classic", "event_gru", "mlp"):
            raise ValueError("Unknown tuning family")
        return self.output_root / family

    def candidates(self, family):
        candidates = self.plan["families"][family]["candidates"]
        ids = [item["id"] for item in candidates]
        if not ids or len(ids) != len(set(ids)) or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", name) for name in ids):
            raise ValueError("Candidate IDs must be unique safe path components")
        return candidates

    def settings(self, family):
        return self.plan.get("training", {}).get(family, {})

    def splits(self):
        return list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
            self.train[self.features], self.train.ct_win, self.train.demo_filename))

    def assert_frozen(self):
        if digest(self.plan_path) != self.plan_sha256:
            raise ValueError("The tuning plan changed after fitting began")
        for path, expected in ((self.states_path, self.hashes["dataset_sha256"]),
                               (self.events_path, self.hashes["events_sha256"]),
                               (self.manifest_path, self.hashes["feature_manifest_sha256"]),
                               (self.zones_path, self.hashes["zones_sha256"])):
            if digest(path) != expected:
                raise ValueError(f"Frozen tuning input changed: {path}")


def load_context(plan_path=DEFAULT_PLAN):
    plan_path = Path(plan_path).resolve()
    plan = read_json(plan_path)
    source = plan["dataset"]
    def source_path(key):
        return project_file(ROOT, source[key])
    states_path, events_path = source_path("states"), source_path("events")
    manifest_path, zones_path = source_path("feature_manifest"), source_path("zones_file")
    hashes = {"dataset_sha256": digest(states_path), "events_sha256": digest(events_path),
              "feature_manifest_sha256": digest(manifest_path), "zones_sha256": digest(zones_path)}
    for plan_key, hash_key in (("states_sha256", "dataset_sha256"), ("events_sha256", "events_sha256"),
                               ("feature_manifest_sha256", "feature_manifest_sha256"), ("zones_sha256", "zones_sha256")):
        if source.get(plan_key, hashes[hash_key]) != hashes[hash_key]:
            raise ValueError(f"Plan source SHA does not match {plan_key}")
    if read_json(manifest_path)["zones_sha256"] != hashes["zones_sha256"]:
        raise ValueError("Tactical features use a different geometry")
    states = pd.read_parquet(states_path)
    train, test, reserved = split_stage_states(states)
    if (train.demo_sha256.nunique(), len(train), test.demo_sha256.nunique(), len(test), reserved["demos"]) != (56, 22808, 9, 3948, 5):
        raise ValueError("Tuning requires the frozen 56/9/5 tactical70 partition")
    features = list(TACTICAL_FEATURES)
    if len(features) != 136 or not np.isfinite(train[features].to_numpy(dtype=np.float32)).all():
        raise ValueError("Expected 136 finite tactical training predictors")
    if plan["evaluation"].get("threshold", .5) != .5 or plan["evaluation"].get("folds", 5) != 5 or plan["evaluation"].get("seed", 42) != 42:
        raise ValueError("Frozen threshold/folds/seed must remain .5/5/42")
    reserved["previously_evaluated_monitoring"] = True
    counts = {"dataset_demos": int(states.demo_sha256.nunique()), "dataset_states": len(states),
        "train_demos": 56, "test_demos": 9, "holdout_demos": 5,
        "train_states": len(train), "test_states": len(test), "holdout_states": reserved["states"],
        "train_rounds": len(train[["demo_sha256", "round"]].drop_duplicates()),
        "test_rounds": len(test[["demo_sha256", "round"]].drop_duplicates())}
    output = (ROOT / plan.get("output_dir", str(states_path.parent / "tuning"))).resolve()
    if not output.is_relative_to(states_path.parent / "tuning"):
        raise ValueError("Tuning outputs must stay in the separate tactical/tuning folder")
    context = TuningContext(plan, plan_path, digest(plan_path), states_path, events_path, manifest_path,
        zones_path, output, features, train, counts, reserved, hashes, sorted(test.demo_sha256.unique()),
        snapshot_keys_sha256(test), snapshot_keys_sha256(states))
    context.assert_frozen()
    return context


def load_train_events(context):
    events = pd.read_parquet(context.events_path)
    events = events[events.split.eq("train")].copy()
    if not set(events.demo_sha256) <= set(context.train.demo_sha256):
        raise ValueError("Events outside training demos")
    left = set(map(tuple, context.train[["demo_sha256", "round"]].drop_duplicates().to_numpy()))
    right = set(map(tuple, events[["demo_sha256", "round"]].drop_duplicates().to_numpy()))
    if left != right:
        raise ValueError("Train events/states round membership differs")
    return events


def candidate_parameters(candidate):
    return {key: value for key, value in candidate.items() if key != "id"}


def freeze_protocol(context, family, runtime=None):
    out = context.directory(family)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "training_complete.json").exists():
        raise ValueError("Completed tuning training exists; preserve it")
    protocol = {"schema_version": 1, "experiment": "tuned", "feature_set": "tactical",
        "plan_sha256": context.plan_sha256, **context.hashes, "features": context.features,
        "family": family, "candidates": context.candidates(family), "training": context.settings(family),
        "evaluation": context.plan["evaluation"], "training_policy": context.plan["training"],
        "train_demo_sha256": sorted(context.train.demo_sha256.unique()), "test_demo_sha256": context.test_demo_sha256,
        "test_snapshot_keys_sha256": context.test_keys_sha256, "snapshot_keys_sha256": context.all_keys_sha256,
        "reserved_holdout": context.reserved, "holdout_reused": True, "monitoring_inference_performed": False,
        "selection_policy": "pooled training OOF accuracy@0.5, then round-weighted Brier, then plan order",
        "runtime": runtime or {}}
    path = out / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError("Existing family protocol differs from the frozen tuning plan")
    write_json(path, protocol)
    return out, protocol


def fit_scaler(frame, features, path):
    x = frame[features].to_numpy(np.float32)
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1
    np.savez(path, mean=mean, scale=scale)
    return mean, scale


def prediction_rows(frame, probability, row_indices=None):
    saved = frame[METADATA].copy()
    saved["row_index"] = np.arange(len(frame)) if row_indices is None else row_indices
    saved["ct_probability"] = probability
    return saved


def epoch_improved(accuracy, brier, best_accuracy, best_brier):
    return accuracy > best_accuracy + 1e-12 or (abs(accuracy - best_accuracy) <= 1e-12 and brier < best_brier - 1e-6)


def select_candidate(results, candidate_order):
    best_accuracy = max(row["accuracy"] for row in results.values())
    eligible = [name for name in candidate_order if best_accuracy - results[name]["accuracy"] <= 1e-12]
    return min(eligible, key=lambda name: (results[name]["round_weighted_brier"], candidate_order.index(name)))


def save_selection(context, family, results, final_epochs=None):
    order = [item["id"] for item in context.candidates(family)]
    selected = select_candidate(results, order)
    candidate = context.candidates(family)[order.index(selected)]
    if family != "classic" and final_epochs is None:
        final_epochs = max(1, int(np.median([fold["best_epoch"] for fold in results[selected]["folds"]])))
    selection = {"schema_version": 1, "family": family, "plan_sha256": context.plan_sha256,
        **context.hashes, "selected_candidate": selected, "selected_parameters": candidate_parameters(candidate),
        "selected_plan_order": order.index(selected), "final_epochs": final_epochs,
        "validation": results[selected], "validation_candidates": results,
        "threshold": .5, "test_used_for_selection": False, "monitoring_used_for_selection": False,
        "selection_policy": "pooled OOF accuracy@.5; equal accuracy→lower round-weighted Brier→plan order"}
    write_json(context.directory(family) / "selection.json", selection)
    return selection


def finish_training(context, family, selection, algorithm, training):
    context.assert_frozen()
    out = context.directory(family)
    names = ["position_model.joblib"] if family == "classic" else ["model.keras", "state_scaler.npz", "tokenizer.json" if family == "event_gru" else "feature_schema.json"]
    names += ["selection.json", "protocol.json", "validation_predictions.parquet"]
    complete = {"schema_version": 1, "family": family, "experiment": "tuned", "feature_set": "tactical",
        "plan_sha256": context.plan_sha256, **context.hashes, **context.counts, "features": context.features,
        "selected_candidate": selection["selected_candidate"], "selected_parameters": selection["selected_parameters"],
        "algorithm": algorithm, "training": training, "holdout_reused": True,
        "monitoring_inference_performed": False, "artifacts": {name: digest(out / name) for name in names}}
    write_json(out / "training_complete.json", complete)
    return complete
