"""Compare equipment/tactical models on the five already-viewed monitoring demos.

Old equipment probabilities are reused from their frozen evaluation. Only the
three new selected combined models run inference, after every fit has finished.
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

from evaluate_stage_holdout import detailed_metrics
from event_gru_predictor import EventGRUPredictor
from state_mlp import StateMLPPredictor
from train_position_model import snapshot_keys_sha256, split_stage_states

ROOT = Path(__file__).resolve().parent
METADATA = ["demo_filename", "demo_sha256", "split", "cohort", "round", "tick", "ct_win"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data/position_dataset_70")
    args = parser.parse_args()
    from tactical_features import TACTICAL_FEATURES
    stage = args.dataset_dir.resolve()
    out, equipment = stage / "tactical", stage / "equipment"
    report_path = out / "monitoring_evaluation.json"
    if report_path.exists():
        raise ValueError("This tactical monitoring evaluation is already complete; preserve it")
    states = pd.read_parquet(out / "position_states.parquet")
    train, test, reserved = split_stage_states(states)
    monitoring = states[states.split.eq("holdout")].copy().reset_index(drop=True)
    if reserved["demos"] != 5:
        raise ValueError("Expected the same five previously evaluated monitoring demos")
    old_states = pd.read_parquet(equipment / "position_states.parquet")
    pd.testing.assert_frame_equal(states[old_states.columns], old_states, check_exact=True)
    old_predictions_path = equipment / "holdout_predictions.parquet"
    old_predictions = pd.read_parquet(old_predictions_path)
    old_report = read_json(equipment / "holdout_evaluation.json")
    if old_report["holdout_snapshot_keys_sha256"] != snapshot_keys_sha256(monitoring):
        raise ValueError("Monitoring keys/labels changed since the previous equipment evaluation")
    # Final files for all three new families are mandatory before any prediction.
    required = [out / "feature_manifest.json", ROOT / "mirage_zones.json", old_predictions_path,
                equipment / "holdout_evaluation.json"]
    for base in (equipment, out):
        required.extend([base / "classic/position_model.joblib", base / "classic/position_model_metrics.json",
            base / "event_gru/model.keras", base / "event_gru/tokenizer.json", base / "event_gru/state_scaler.npz",
            base / "event_gru/metrics.json", base / "event_gru/protocol.json", base / "event_gru/validation_selection.json",
            base / "mlp/model.keras", base / "mlp/state_scaler.npz", base / "mlp/feature_schema.json",
            base / "mlp/metrics.json", base / "mlp/protocol.json", base / "mlp/validation_selection.json"])
    required.append(out / "classic/protocol.json")
    frozen = {}
    for path in required:
        if not path.is_file():
            raise ValueError(f"All models must be final before monitoring: missing {path}")
        frozen[path.relative_to(ROOT).as_posix()] = digest(path)
    for relative, old_hash in old_report["frozen_artifacts"].items():
        if digest(ROOT / relative) != old_hash:
            raise ValueError("Equipment baseline artifact no longer matches its saved predictions")
    zones_sha = digest(ROOT / "mirage_zones.json")
    data_sha = digest(out / "position_states.parquet")
    definitions = []
    for family, directory, variant in [("classic", "classic", "С позициями"),
                                        ("gru", "event_gru", "События + позиции"), ("mlp", "mlp", "С позициями")]:
        folder = out / directory
        report = read_json(folder / ("position_model_metrics.json" if family == "classic" else "metrics.json"))
        protocol = read_json(folder / "protocol.json")
        if report["dataset_sha256"] != data_sha or report["zones_sha256"] != zones_sha or protocol["zones_sha256"] != zones_sha:
            raise ValueError("Tactical model data/geometry hash mismatch")
        if (set(protocol["train_demo_sha256"]) != set(train.demo_sha256)
                or set(protocol["test_demo_sha256"]) != set(test.demo_sha256)
                or protocol["reserved_holdout"]["demo_sha256"] != reserved["demo_sha256"]):
            raise ValueError("Tactical models use different partitions")
        definitions.append({"family": family, "directory": folder, "algorithm": report["models"][variant]["algorithm"]})
    write_json(out / "monitoring_frozen_models.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": frozen, "holdout_reused": True, "baseline_predictions_reused": True,
        "policy": "All final combined models frozen; no fitting, threshold tuning or model selection on monitoring"})
    events = pd.read_parquet(stage / "events/events.parquet")
    selected_events = events[events.split.eq("holdout")]
    if not np.isfinite(monitoring[TACTICAL_FEATURES].to_numpy(dtype=np.float32)).all():
        raise ValueError("Invalid tactical monitoring predictors")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    models, rows = {}, []
    for definition in definitions:
        family = definition["family"]
        previous = old_predictions[old_predictions.stage.eq(70) & old_predictions.family.eq(family)].reset_index(drop=True)
        pd.testing.assert_frame_equal(previous[METADATA], monitoring[METADATA], check_exact=True)
        p = previous.ct_probability.to_numpy(dtype=np.float64)
        old_key = f"equipment/{family}"
        old_algorithm = old_report["models"][f"70/{family}"]["algorithm"]
        models[old_key] = {"experiment": "equipment", "family": family, "algorithm": old_algorithm,
                           **detailed_metrics(monitoring, p)}
        frame = monitoring[METADATA].copy()
        frame["experiment"], frame["family"], frame["algorithm"], frame["ct_probability"] = "equipment", family, old_algorithm, p
        rows.append(frame)
        folder = definition["directory"]
        if family == "classic":
            bundle = joblib.load(folder / "position_model.joblib")
            if bundle["features"] != list(TACTICAL_FEATURES):
                raise ValueError("Tactical LR feature schema mismatch")
            probability = bundle["model"].predict_proba(monitoring[bundle["features"]])[:, list(bundle["model"].classes_).index(1)]
            del bundle
        elif family == "gru":
            predictor = EventGRUPredictor(folder).load()
            probability = predictor.predict(monitoring, selected_events)
            del predictor
        else:
            predictor = StateMLPPredictor(folder).load()
            probability = predictor.predict(monitoring)
            del predictor
        probability = np.asarray(probability, dtype=np.float64)
        if probability.shape != (len(monitoring),) or not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
            raise ValueError("Invalid tactical probabilities")
        key = f"tactical/{family}"
        models[key] = {"experiment": "tactical", "family": family, "algorithm": definition["algorithm"],
                       **detailed_metrics(monitoring, probability)}
        frame = monitoring[METADATA].copy()
        frame["experiment"], frame["family"], frame["algorithm"], frame["ct_probability"] = "tactical", family, definition["algorithm"], probability
        rows.append(frame)
        print(f"Repeated monitoring {key}: accuracy={models[key]['accuracy']:.6f}, Brier={models[key]['brier']:.6f}", flush=True)
        tf.keras.backend.clear_session()
        gc.collect()
    for path, old_hash in frozen.items():
        if digest(ROOT / path) != old_hash:
            raise ValueError("A frozen artifact changed during monitoring inference")
    comparison = {family: {"accuracy_change_pp": 100 * (models[f"tactical/{family}"]["accuracy"] - models[f"equipment/{family}"]["accuracy"]),
        "brier_change": models[f"tactical/{family}"]["brier"] - models[f"equipment/{family}"]["brier"],
        "round_weighted_brier_change": models[f"tactical/{family}"]["round_weighted_brier"] - models[f"equipment/{family}"]["round_weighted_brier"]}
        for family in ("classic", "gru", "mlp")}
    report = {"schema_version": 1, "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": data_sha, "zones_sha256": zones_sha, "monitoring_snapshot_keys_sha256": snapshot_keys_sha256(monitoring),
        "monitoring_demos": reserved["demos"], "monitoring_states": len(monitoring), "monitoring_rounds": reserved["rounds"],
        "holdout_reused": True, "previously_evaluated": True, "fresh_holdout": False, "baseline_predictions_reused": True,
        "monitoring_used_for_selection": False, "threshold": .5, "models": models, "comparison": comparison,
        "evaluation": "Three new fixed selected combined models; old baseline probabilities reused; identical five previously viewed monitoring demos",
        "limitation": "Both evaluation sets were viewed before this exploratory feature experiment; confirm later on a newly reserved holdout",
        "frozen_artifacts": frozen}
    all_rows = pd.concat(rows, ignore_index=True)
    all_rows["stage"] = 70
    all_rows.to_parquet(out / "monitoring_predictions.parquet", index=False)
    write_json(report_path, report)
    print(json.dumps({"monitoring_demos": 5, "monitoring_states": len(monitoring), "comparison": comparison}, indent=2), flush=True)


if __name__ == "__main__":
    main()
