"""Append23 current-height features without changing the frozen136-feature data."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from height_features import (SCHEMA_VERSION, HEIGHT_FEATURES, HEIGHT_MODEL_FEATURES,
                             height_frame_features, feature_definitions)
from tactical_features import TACTICAL_FEATURES

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/position_dataset_70"
KEYS = ["demo_sha256", "round", "tick"]
METADATA = ["demo_filename", "demo_sha256", "split", "cohort", "round", "tick", "ct_win"]


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def build(source=SOURCE, out=SOURCE / "height"):
    source, out = Path(source).resolve(), Path(out).resolve()
    if out in {source, *(source / name for name in ("tactical", "equipment", "events", "interactions"))}:
        raise ValueError("Height data require a separate experiment directory")
    output_names = ("position_states.parquet", "feature_manifest.json", "data_validation.json")
    if any((out / name).exists() or (out / (name + ".tmp")).exists() for name in output_names):
        raise ValueError("Complete or partial height dataset exists; preserve it")
    paths = {"tactical_states": source / "tactical/position_states.parquet",
        "tactical_manifest": source / "tactical/feature_manifest.json",
        "player_equipment": source / "equipment/player_equipment.parquet",
        "equipment_manifest": source / "equipment/dataset_manifest.json",
        "feature_code": ROOT / "height_features.py", "builder_code": Path(__file__).resolve(),
        "test_code": ROOT / "test_height_features.py"}
    fingerprints = {name: digest(path) for name, path in paths.items()}
    tactical_manifest = json.loads(paths["tactical_manifest"].read_text(encoding="utf-8"))
    equipment_manifest = json.loads(paths["equipment_manifest"].read_text(encoding="utf-8"))
    if tactical_manifest["states_sha256"] != fingerprints["tactical_states"]:
        raise ValueError("Frozen tactical states differ from their manifest")
    if equipment_manifest["players_sha256"] != fingerprints["player_equipment"]:
        raise ValueError("Frozen player equipment differs from its manifest")
    states = pd.read_parquet(paths["tactical_states"])
    players = pd.read_parquet(paths["player_equipment"])
    if (len(states) != 29090 or len(states.columns) != 143 or len(players) != 290900
            or set(states.columns) != set(METADATA + TACTICAL_FEATURES)):
        raise ValueError("Expected the unchanged29090-state/136-feature source")
    if states.duplicated(KEYS).any() or players.duplicated(KEYS + ["steamid"]).any():
        raise ValueError("Duplicate source state/player key")
    grouped = players.groupby(KEYS, sort=False)
    counts = grouped.size()
    if not counts.eq(10).all() or set(counts.index) != set(map(tuple, states[KEYS].to_numpy())):
        raise ValueError("Expected ten current player rows at every exact source key")
    sides = players.groupby(KEYS + ["side"]).size()
    if set(players.side) != {"CT", "T"} or not sides.eq(5).all() or len(sides) != 2 * len(states):
        raise ValueError("Expected the original5+5 roster at each state")
    if states.groupby("demo_sha256").split.nunique().max() != 1:
        raise ValueError("Demo appears in more than one split")
    splits = states.groupby("demo_sha256").split.first().to_dict()
    if not players.split.eq(players.demo_sha256.map(splits)).all():
        raise ValueError("Player and state splits differ")
    if states.groupby("split").demo_sha256.nunique().to_dict() != {"train": 56, "test": 9, "holdout": 5}:
        raise ValueError("Original56/9/5 demo membership counts changed")
    if set(HEIGHT_FEATURES) & set(states.columns):
        raise ValueError("Height feature name collides with source")
    fields = [*KEYS, "steamid", "side", "hp", "world_x", "world_y", "world_z"]
    frames = {key: group[fields].to_dict("records") for key, group in grouped}
    additions = []
    for number, state in enumerate(states.itertuples(index=False), 1):
        frame = frames[(state.demo_sha256, state.round, state.tick)]
        for side, count in (("CT", state.ct_alive), ("T", state.t_alive)):
            if sum(p["side"] == side and p["hp"] > 0 for p in frame) != count:
                raise ValueError("Current alive players differ from baseline state")
        additions.append(height_frame_features(frame, state.tick, demo_sha256=state.demo_sha256, round_number=state.round))
        if number % 5000 == 0:
            print(f"Height states {number}/{len(states)}", flush=True)
    new = pd.DataFrame(additions, columns=HEIGHT_FEATURES, index=states.index)
    if not np.isfinite(new.to_numpy()).all():
        raise ValueError("Missing/non-finite derived height features")
    result = pd.concat([states, new], axis=1)
    pd.testing.assert_frame_equal(result[states.columns], states, check_exact=True)
    if {name: digest(path) for name, path in paths.items()} != fingerprints:
        raise ValueError("Source data/code changed during height build")
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / "position_states.parquet.tmp"
    result.to_parquet(temporary, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(temporary), result, check_exact=True)
    temporary.replace(out / "position_states.parquet")
    counts_by_split = {str(split): {"demos": int(group.demo_sha256.nunique()),
        "rounds": len(group[["demo_sha256", "round"]].drop_duplicates()), "states": len(group)}
        for split, group in states.groupby("split", sort=False)}
    hashes_unchanged = {name: digest(path) for name, path in paths.items()} == fingerprints
    if not hashes_unchanged:
        raise ValueError("Source data/code changed while saving height data")
    manifest = {"schema_version": SCHEMA_VERSION, "experiment": "hgb_current_height_ablation",
        "created_utc": datetime.now(timezone.utc).isoformat(), "states": len(result), "player_rows": len(players),
        "feature_count": len(HEIGHT_MODEL_FEATURES), "features": HEIGHT_MODEL_FEATURES,
        "feature_sets": {"baseline": TACTICAL_FEATURES, "height": HEIGHT_MODEL_FEATURES},
        "new_features": {"height": HEIGHT_FEATURES}, "definitions": feature_definitions(),
        "states_sha256": digest(out / "position_states.parquet"), "input_hashes": fingerprints,
        "input_paths": {key: path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
                        for key, path in paths.items()}, "counts_by_split": counts_by_split,
        "source_columns_preserved_exactly": states.columns.tolist(),
        "causality": "Exact current demo/round/tick; live world coordinates only; no future/events/movement/label as predictors",
        "monitoring": "Original56train/9test/5previously-reused holdout unchanged; not a fresh test",
        "limitations": ["Horizontal nearest neighbour is not visibility or navigable distance",
                        "Absolute height is map-specific; no subjective floor thresholds",
                        "Spectator state of both sides is intended for replay analysis"]}
    write_json(out / "feature_manifest.json", manifest)
    write_json(out / "data_validation.json", {"status": "passed", "source_columns_exact": True,
        "source_hashes_unchanged": hashes_unchanged, "source_columns": len(states.columns),
        "states": len(result), "features": len(HEIGHT_MODEL_FEATURES), "added_features": len(HEIGHT_FEATURES),
        "duplicate_state_keys": 0, "duplicate_player_keys": 0, "players_per_state": 10,
        "alive_counts_match_source": True, "finite_new_features": True, "counts_by_split": counts_by_split,
        "states_sha256": manifest["states_sha256"], "input_hashes": fingerprints})
    print(json.dumps({"status": "READY", "states": len(result), "features": [136, len(HEIGHT_MODEL_FEATURES)],
        "counts_by_split": counts_by_split, "states_sha256": manifest["states_sha256"]}, indent=2), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=SOURCE / "height")
    args = parser.parse_args()
    build(args.source_dir, args.output_dir)


if __name__ == "__main__":
    main()
