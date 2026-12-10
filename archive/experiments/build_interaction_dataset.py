"""Append44 player interactions and44 causal movement features, preserving136."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from interaction_features import (SCHEMA_VERSION, INTERACTION_FEATURES, MOVEMENT_FEATURES,
    INTERACTION_MODEL_FEATURES, MOVEMENT_MODEL_FEATURES, interaction_frame_features,
    movement_frame_features, feature_definitions)
from tactical_features import TACTICAL_FEATURES, DEFAULT_ZONES, load_zones

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/position_dataset_70"
KEYS = ["demo_sha256", "round", "tick"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=SOURCE / "interactions")
    args = parser.parse_args()
    source, out = args.source_dir.resolve(), args.output_dir.resolve()
    if out == source or out in [source / name for name in ("equipment", "tactical", "events")]:
        parser.error("Use a separate experiment folder")
    if (out / "position_states.parquet").exists() or (out / "feature_manifest.json").exists():
        parser.error("Completed or partial data exists; preserve it and choose a separate output folder")
    paths = {"tactical_states": source / "tactical/position_states.parquet",
             "tactical_manifest": source / "tactical/feature_manifest.json",
             "player_equipment": source / "equipment/player_equipment.parquet",
             "equipment_manifest": source / "equipment/dataset_manifest.json", "zones": DEFAULT_ZONES,
             "feature_code": ROOT / "interaction_features.py", "builder_code": Path(__file__).resolve()}
    fingerprints = {name: digest(path) for name, path in paths.items()}
    states, players = pd.read_parquet(paths["tactical_states"]), pd.read_parquet(paths["player_equipment"])
    equipment_manifest = json.loads(paths["equipment_manifest"].read_text(encoding="utf-8"))
    tick_rates = {row["sha256"]: float(row["tick_rate"]) for row in equipment_manifest["files"]}
    if set(tick_rates) != set(states.demo_sha256) or not all(np.isfinite(rate) and rate > 0 for rate in tick_rates.values()):
        raise ValueError("Missing or invalid per-demo tick rate")
    if equipment_manifest["players_sha256"] != fingerprints["player_equipment"]:
        raise ValueError("Player equipment source differs from its manifest")
    if states.duplicated(KEYS).any() or players.duplicated(KEYS + ["steamid"]).any():
        raise ValueError("Duplicated source keys")
    counts = players.groupby(KEYS).size()
    if not counts.eq(10).all() or set(counts.index) != set(map(tuple, states[KEYS].to_numpy())):
        raise ValueError("Expected exactly ten current player rows per source snapshot")
    if states.groupby("demo_sha256").split.nunique().max() != 1:
        raise ValueError("Demo split leakage")
    split_lookup = states.groupby("demo_sha256").split.first().to_dict()
    if not players.split.eq(players.demo_sha256.map(split_lookup)).all():
        raise ValueError("Player split differs from source states")
    if set(INTERACTION_FEATURES + MOVEMENT_FEATURES) & set(states.columns):
        raise ValueError("New feature name collides with source")
    zones = load_zones()
    additions = [None] * len(states)
    state_groups = states.groupby(["demo_sha256", "round"], sort=False).indices
    grouped_players = players.groupby(["demo_sha256", "round"], sort=False)
    for number, ((demo, round_number), group) in enumerate(grouped_players, 1):
        history = group.to_dict("records")
        frames = {}
        for row in history:
            frames.setdefault(int(row["tick"]), []).append(row)
        for index in state_groups[(demo, round_number)]:
            state = states.iloc[index].to_dict()
            tick = int(state["tick"])
            current = frames[tick]
            interactions = interaction_frame_features(current, state, tick, zones=zones)
            movement = movement_frame_features(current, history, tick, demo_sha256=demo,
                round_number=round_number, tactical=state, tick_rate=tick_rates[demo], zones=zones)
            additions[index] = {**interactions, **movement}
        if number % 250 == 0:
            print(f"Feature rounds {number}/{len(state_groups)}", flush=True)
    if any(row is None for row in additions):
        raise ValueError("Unprocessed source state")
    new = pd.DataFrame(additions, columns=INTERACTION_FEATURES + MOVEMENT_FEATURES, index=states.index)
    if not np.isfinite(new.to_numpy()).all():
        raise ValueError("Missing/non-finite generated features")
    result = pd.concat([states, new], axis=1)
    pd.testing.assert_frame_equal(result[states.columns], states, check_exact=True)
    if {name: digest(path) for name, path in paths.items()} != fingerprints:
        raise ValueError("Source data/code changed during build")
    out.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out / "position_states.parquet", index=False)
    saved = pd.read_parquet(out / "position_states.parquet")
    pd.testing.assert_frame_equal(saved, result, check_exact=True)
    history_summary = {}
    for lag in (5, 10):
        available = new[f"movement_{lag}s_history_available"].eq(1)
        history_summary[f"{lag}s"] = {"available": int(available.sum()), "unavailable": int((~available).sum()),
            "actual_seconds_counts": {str(k): int(v) for k, v in new.loc[available, f"movement_{lag}s_actual_seconds"].value_counts().sort_index().items()}}
    counts_by_split = {str(name): {"demos": int(group.demo_sha256.nunique()),
        "rounds": len(group[["demo_sha256", "round"]].drop_duplicates()), "states": len(group)}
        for name, group in states.groupby("split", sort=False)}
    manifest = {"schema_version": SCHEMA_VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "hgb_player_interaction_movement_ablation", "states": len(result), "player_rows": len(players),
        "feature_count": len(MOVEMENT_MODEL_FEATURES), "features": MOVEMENT_MODEL_FEATURES,
        "feature_sets": {"baseline": TACTICAL_FEATURES, "interactions": INTERACTION_MODEL_FEATURES, "movement": MOVEMENT_MODEL_FEATURES},
        "new_features": {"interactions": INTERACTION_FEATURES, "movement": MOVEMENT_FEATURES},
        "states_sha256": digest(out / "position_states.parquet"), "input_hashes": fingerprints,
        "input_paths": {key: str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path) for key, path in paths.items()},
        "counts_by_split": counts_by_split, "history_availability": history_summary,
        "tick_rates_by_demo": tick_rates,
        "source_columns_preserved_exactly": states.columns.tolist(), "definitions": feature_definitions(),
        "causality": "Exact current rows; past endpoints from same demo+round and same player, tick<=t-lag; no future/label/identity as predictors",
        "monitoring": "Original56train/9test/5previously-seen holdout unchanged; no fresh-test claim",
        "limitations": ["2D straight-line distances ignore walls and height; proximity is not visibility or guaranteed trade support",
            "5-second sampled endpoints are not full paths; missing target history is explicitly marked, no future filling",
            "Uses full spectator state of both sides for replay analysis, not information available to a live player"]}
    write_json(out / "feature_manifest.json", manifest)
    validation = {"status": "passed", "source_columns_exact": True, "source_hashes_unchanged": True,
        "duplicate_state_keys": 0, "duplicate_player_keys": 0, "players_per_state": 10,
        "finite_new_features": True, "rounds": len(state_groups), "counts_by_split": counts_by_split,
        "history_availability": history_summary, "features": len(MOVEMENT_MODEL_FEATURES),
        "states_sha256": manifest["states_sha256"], "input_hashes": fingerprints}
    write_json(out / "data_validation.json", validation)
    print(json.dumps({"status": "READY", "states": len(result), "features": [136, len(INTERACTION_MODEL_FEATURES), len(MOVEMENT_MODEL_FEATURES)],
        "counts_by_split": counts_by_split, "history_availability": history_summary}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
