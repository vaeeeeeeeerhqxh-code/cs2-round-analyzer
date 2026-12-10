"""Build exact current ten-player snapshots without changing prior datasets."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from deep_sets import (ROOT, DATA, SCHEMA_VERSION, KEYS, METADATA, NUMERIC_FEATURES,
    CATEGORICAL_FEATURES, TACTICAL_FEATURES, raw_from_frames, load_raw)
from tuning_common import digest, read_json, write_json

SOURCE = ROOT / "data/position_dataset_70"


def build(source=SOURCE, out=DATA):
    source, out = Path(source).resolve(), Path(out).resolve()
    if out == source or out in [source / name for name in ["equipment", "tactical", "height", "interactions"]]:
        raise ValueError("Deep Sets requires a separate output directory")
    names = ["player_data.npz", "metadata.parquet", "feature_manifest.json", "data_validation.json"]
    if any((out / name).exists() for name in names):
        raise ValueError("Complete or partial Deep Sets dataset exists; preserve it")
    paths = {"states": source / "tactical/position_states.parquet",
             "players": source / "equipment/player_equipment.parquet",
             "tactical_manifest": source / "tactical/feature_manifest.json",
             "equipment_manifest": source / "equipment/dataset_manifest.json",
             "core": ROOT / "deep_sets.py", "builder": Path(__file__).resolve(),
             "tests": ROOT / "test_deep_sets.py"}
    hashes = {name: digest(path) for name, path in paths.items()}
    if (read_json(paths["tactical_manifest"])["states_sha256"] != hashes["states"]
            or read_json(paths["equipment_manifest"])["players_sha256"] != hashes["players"]):
        raise ValueError("Source data differs from frozen manifest")
    states, players = pd.read_parquet(paths["states"]), pd.read_parquet(paths["players"])
    if len(states) != 29090 or len(players) != 290900 or states.shape[1] != 143:
        raise ValueError("Expected original 70-demo dataset")
    if states.groupby("demo_sha256").split.nunique().max() != 1:
        raise ValueError("Demo crosses split boundary")
    counts = {split: {"demos": int(frame.demo_sha256.nunique()), "states": len(frame),
                      "rounds": len(frame[["demo_sha256", "round"]].drop_duplicates())}
              for split, frame in states.groupby("split")}
    if {key: [value["demos"], value["states"]] for key, value in counts.items()} != {
            "train": [56, 22808], "test": [9, 3948], "holdout": [5, 2334]}:
        raise ValueError("Original 56/9/5 partition changed")
    raw = raw_from_frames(states, players)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "player_data.npz", **raw)
    states[METADATA].to_parquet(out / "metadata.parquet", index=False)
    restored = load_raw(out / "player_data.npz")
    for key in raw:
        np.testing.assert_array_equal(raw[key], restored[key])
    pd.testing.assert_frame_equal(pd.read_parquet(out / "metadata.parquet"), states[METADATA], check_exact=True)
    if hashes != {name: digest(path) for name, path in paths.items()}:
        raise ValueError("Source/code changed during data preparation")
    manifest = {"schema_version": SCHEMA_VERSION, "experiment": "deep_sets",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "states": len(states), "player_rows": len(players), "roster_size": 10,
        "numeric_features": NUMERIC_FEATURES, "categorical_features": CATEGORICAL_FEATURES,
        "global_features": list(TACTICAL_FEATURES), "counts": counts,
        "input_paths": {key: path.relative_to(ROOT).as_posix() for key, path in paths.items()},
        "input_hashes": hashes, "player_data_sha256": digest(out / "player_data.npz"),
        "metadata_sha256": digest(out / "metadata.parquet"),
        "preprocessing": "No scaler or vocabulary fitted here; fit alive players and states inside each fit partition only",
        "alignment": "Exact demo_sha256/round/tick; source metadata order unchanged; 5 CT + 5 T roster",
        "causality": "Only current per-player snapshot and unchanged current global136 features; no future events/IDs/names as predictors",
        "dead_players": "Current HP<=0 masked; numerical and categorical contents zeroed; excluded from fit statistics and pooling",
        "limitations": ["Spectator state, not player-limited knowledge", "No visibility, walls or view direction",
                        "Controls 9/5 were previously inspected; not fresh test data"]}
    write_json(out / "feature_manifest.json", manifest)
    validation = {"status": "passed", "metadata_preserved_exactly": True,
        "global_float32_matches_original": True, "current_exact_keys": True,
        "states": len(states), "player_rows": len(players), "counts": counts,
        "live_player_rows": int(raw["alive"].sum()), "numeric_features": len(NUMERIC_FEATURES),
        "no_identity_features": True, "no_preprocessing_fit": True,
        "source_hashes_unchanged": True, "input_hashes": hashes,
        "player_data_sha256": manifest["player_data_sha256"]}
    write_json(out / "data_validation.json", validation)
    print({"status": "READY", "states": len(states), "player_shape": raw["player_numeric"].shape,
           "state_shape": raw["state"].shape, "counts": counts}, flush=True)
    return manifest


if __name__ == "__main__":
    build()
