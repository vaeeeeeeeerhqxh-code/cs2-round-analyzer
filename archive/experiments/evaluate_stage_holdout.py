"""Evaluate six already frozen 50/70-stage selected models on the same fresh demos.

This is deliberately separate from training. No estimator, scaler or tokenizer
is fitted here, and missing final artifacts block all holdout inference.
"""

import argparse
import gc
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from equipment_features import ENRICHED_POSITION_FEATURES
from event_gru_predictor import EventGRUPredictor
from state_mlp import StateMLPPredictor
from train_position_model import evaluate, round_weights, snapshot_keys_sha256, split_stage_states

ROOT = Path(__file__).resolve().parent
METADATA = ["demo_filename", "demo_sha256", "split", "cohort", "round", "tick", "ct_win"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def detailed_metrics(states, probability):
    result = {**evaluate(states.ct_win, probability, round_weights(states)), "per_demo": {}}
    for demo, subset in states.groupby("demo_filename", sort=True):
        result["per_demo"][demo] = evaluate(subset.ct_win, probability[subset.index], round_weights(subset))
    first = states.sort_values("tick").drop_duplicates(["demo_sha256", "round"])
    result["round_start_accuracy"] = float(np.mean((probability[first.index] >= .5) == first.ct_win.to_numpy()))
    result["round_start_brier"] = float(brier_score_loss(first.ct_win, probability[first.index]))
    result["phases"] = {label: evaluate(states.loc[mask, "ct_win"], probability[mask], round_weights(states.loc[mask]))
        for label, mask in [("5v5", states.ct_alive.eq(5) & states.t_alive.eq(5)),
                            ("preplant", states.bomb_planted.eq(0)), ("postplant", states.bomb_planted.eq(1))] if mask.any()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data/position_dataset_70")
    parser.add_argument("--previous-dataset-dir", type=Path, default=ROOT / "data/position_dataset_50")
    args = parser.parse_args()
    stage_dir, previous = args.dataset_dir.resolve(), args.previous_dataset_dir.resolve()
    out = stage_dir / "equipment"
    report_path = out / "holdout_evaluation.json"
    if report_path.exists():
        raise ValueError("Fresh holdout has already been evaluated; preserve that report")
    states_path, events_path = out / "position_states.parquet", stage_dir / "events/events.parquet"
    states = pd.read_parquet(states_path)
    train, monitoring, reservation = split_stage_states(states)
    holdout = states[states.split.eq("holdout")].copy().reset_index(drop=True)
    if reservation["demos"] != 5 or not holdout.cohort.eq("fresh_holdout_70").all():
        raise ValueError("Expected the five pre-reserved fresh_holdout_70 demos")
    old_states = pd.read_parquet(previous / "equipment/position_states.parquet")
    if set(holdout.demo_sha256) & set(old_states.demo_sha256):
        raise ValueError("Fresh holdout overlaps the previous 50-demo stage")
    old_monitoring = old_states[old_states.split.eq("test")]
    if snapshot_keys_sha256(monitoring) != snapshot_keys_sha256(old_monitoring):
        raise ValueError("The monitoring test changed between stages")
    # Build a manifest of *all six* final models before touching holdout predictors.
    definitions, frozen = [], {}
    for stage, directory in ((50, previous), (70, stage_dir)):
        equipment = directory / "equipment"
        required = [equipment / "classic/position_model.joblib", equipment / "classic/position_model_metrics.json",
                    equipment / "event_gru/model.keras", equipment / "event_gru/tokenizer.json",
                    equipment / "event_gru/state_scaler.npz", equipment / "event_gru/metrics.json",
                    equipment / "event_gru/protocol.json", equipment / "event_gru/validation_selection.json",
                    equipment / "mlp/model.keras", equipment / "mlp/state_scaler.npz",
                    equipment / "mlp/feature_schema.json", equipment / "mlp/metrics.json",
                    equipment / "mlp/protocol.json", equipment / "mlp/validation_selection.json"]
        if stage == 70:
            required.append(equipment / "classic/protocol.json")
        for path in required:
            if not path.is_file():
                raise ValueError(f"All training must finish before holdout inference: missing {path}")
            frozen[path.relative_to(ROOT).as_posix()] = digest(path)
        data_sha = digest(equipment / "position_states.parquet")
        reports = {"classic": read_json(equipment / "classic/position_model_metrics.json"),
                   "gru": read_json(equipment / "event_gru/metrics.json"),
                   "mlp": read_json(equipment / "mlp/metrics.json")}
        for report in reports.values():
            if report["dataset_sha256"] != data_sha:
                raise ValueError("A frozen model belongs to a different dataset")
        if stage == 70:
            for family in ("classic", "gru", "mlp"):
                protocol = read_json(equipment / ("event_gru" if family == "gru" else family) / "protocol.json")
                if (protocol["reserved_holdout"]["demo_sha256"] != reservation["demo_sha256"]
                        or set(protocol["train_demo_sha256"]) & set(holdout.demo_sha256)
                        or set(protocol["test_demo_sha256"]) & set(holdout.demo_sha256)):
                    raise ValueError("Holdout was not excluded from a model's frozen protocol")
        for family, variant in (("classic", "С позициями"), ("gru", "События + позиции"), ("mlp", "С позициями")):
            definitions.append({"stage": stage, "family": family, "directory": equipment,
                "algorithm": reports[family]["models"][variant]["algorithm"]})
    write_json(out / "holdout_frozen_models.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": frozen, "reservation": reservation, "policy": "all six models frozen; no fitting/selection on this holdout"})
    # All final models exist and their selections are frozen. Holdout inference starts here.
    if not np.isfinite(holdout[ENRICHED_POSITION_FEATURES].to_numpy(dtype=np.float32)).all():
        raise ValueError("Non-finite holdout predictors")
    events = pd.read_parquet(events_path)
    holdout_events = events[events.split.eq("holdout")].copy()
    if set(holdout_events.demo_sha256) != set(holdout.demo_sha256):
        raise ValueError("Holdout event/state membership differs")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    results, rows = {}, []
    for definition in definitions:
        family, equipment = definition["family"], definition["directory"]
        key = f"{definition['stage']}/{family}"
        if family == "classic":
            bundle = joblib.load(equipment / "classic/position_model.joblib")
            if bundle["features"] != list(ENRICHED_POSITION_FEATURES):
                raise ValueError("Classic selected model has a different feature schema")
            probability = bundle["model"].predict_proba(holdout[bundle["features"]])[:, list(bundle["model"].classes_).index(1)]
            del bundle
        elif family == "gru":
            predictor = EventGRUPredictor(equipment / "event_gru").load()
            probability = predictor.predict(holdout, holdout_events)
            del predictor
        else:
            predictor = StateMLPPredictor(equipment / "mlp").load()
            probability = predictor.predict(holdout)
            del predictor
        # A common dtype keeps report metrics identical after concatenating
        # float32 neural and float64 classical predictions into one table.
        probability = np.asarray(probability, dtype=np.float64)
        if len(probability) != len(holdout) or not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
            raise ValueError("Invalid frozen-model probabilities")
        results[key] = {"stage": definition["stage"], "family": family, "algorithm": definition["algorithm"],
                        **detailed_metrics(holdout, probability)}
        frame = holdout[METADATA].copy()
        frame["stage"], frame["family"], frame["algorithm"], frame["ct_probability"] = definition["stage"], family, definition["algorithm"], probability
        rows.append(frame)
        print(f"Fresh holdout {key} {definition['algorithm']}: accuracy={results[key]['accuracy']:.5f}, Brier={results[key]['brier']:.6f}", flush=True)
        tf.keras.backend.clear_session()
        gc.collect()
    for path, old_hash in frozen.items():
        if digest(ROOT / path) != old_hash:
            raise ValueError("A frozen artifact changed during holdout evaluation")
    comparison = {family: {"accuracy_change_pp": 100 * (results[f"70/{family}"]["accuracy"] - results[f"50/{family}"]["accuracy"]),
        "brier_change": results[f"70/{family}"]["brier"] - results[f"50/{family}"]["brier"],
        "log_loss_change": results[f"70/{family}"]["log_loss"] - results[f"50/{family}"]["log_loss"]}
        for family in ("classic", "gru", "mlp")}
    report = {"schema_version": 1, "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": digest(states_path), "events_sha256": digest(events_path),
        "holdout_snapshot_keys_sha256": snapshot_keys_sha256(holdout), "holdout_demos": 5,
        "holdout_states": len(holdout), "holdout_rounds": reservation["rounds"],
        "holdout_demo_sha256": reservation["demo_sha256"], "models": results, "comparison": comparison,
        "test_used_for_selection": False, "holdout_used_for_selection": False,
        "evaluation": "One prediction pass for each of six frozen selected models on identical fresh anchors",
        "limitation": "Five demo groups only; this holdout becomes a monitoring benchmark after this report",
        "frozen_artifacts": frozen}
    pd.concat(rows, ignore_index=True).to_parquet(out / "holdout_predictions.parquet", index=False)
    write_json(report_path, report)
    print(json.dumps({"holdout_demos": 5, "holdout_states": len(holdout), "comparison": comparison}, indent=2), flush=True)


if __name__ == "__main__":
    main()
