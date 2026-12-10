"""Append fixed Mirage regions and causal C4 features to the stage100 with exact preservation of previous70 rows.

Reads existing parquet files only. Does not parse or download demos, fit models,
change splits, or overwrite the earlier equipment dataset.
"""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from collection_100_sources import replace_with_retry

from equipment_features import ENRICHED_POSITION_FEATURES
from tactical_features import (C4_FEATURES, DEFAULT_ZONES, TACTICAL_EXTRA_FEATURES, TACTICAL_FEATURES,
                               TACTICAL_SCHEMA_VERSION, ZONE_FEATURES, ZONE_NAMES, load_zones,
                               tactical_frame_analysis, tactical_frame_features, zones_sha256)

from project_paths import ROOT
SOURCE = ROOT / "data" / "position_dataset_100"


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    replace_with_retry(temporary,path)


def causal_self_checks(zones):
    """Small meaningful counterexamples for the shared training/replay API."""
    checks = {}
    base = {"side": "T", "hp": 100, "x": 560.04, "y": 760.04, "inventory": "ak47,c4", "inventory_known": 1, "tick": 10}
    empty = {**base, "inventory": "ak47"}
    analyze = lambda players, events: tactical_frame_analysis(players, 5, events, 10, zones=zones, tick_rate=2)
    original = analyze([base], [])
    future = {"event_type": "BOMB_PLANT", "tick": 11, "position_known": 1, "x": float("inf"), "y": float("nan")}
    checks["future_event_and_its_invalid_coordinates_ignored"] = analyze([base], [future]) == original
    checks["dead_carrier_ignored"] = analyze([{**base, "hp": 0}], [])["features"]["c4_carried"] == 0
    unknown = analyze([empty], [])
    checks["missing_event_state_is_explicitly_unknown"] = unknown["features"]["c4_unknown"] == 1 and unknown["metadata"]["c4"]["status"] == "unknown"
    checks["current_inventory_can_establish_carried_without_events"] = original["features"]["c4_carried"] == 1 and original["features"]["c4_unknown"] == 0
    drop = {"event_type": "BOMB_DROP", "tick": 2, "position_known": 1, "x": .5, "y": .5}
    observed_drop = analyze([empty], [drop])
    checks["drop_is_aged_observation_not_exact_current_position"] = (observed_drop["metadata"]["c4"]["drop_observation"]["position_is_current"] is False
        and observed_drop["metadata"]["c4"]["drop_observation"]["approximate"] is True
        and observed_drop["features"]["c4_seconds_since_drop"] == 4)
    for kind in ["BOMB_PICKUP", "BOMB_BEGIN_PLANT", "BOMB_ABORT_PLANT"]:
        result = analyze([empty], [drop, {"event_type": kind, "tick": 3}])
        checks[f"drop_invalidated_by_{kind}"] = result["features"]["c4_dropped_observed"] == 0 and result["metadata"]["c4"]["drop_observation"] is None
    checks["current_carrier_invalidates_old_drop_marker"] = analyze([base], [drop])["metadata"]["c4"]["drop_observation"] is None
    plant = {"event_type": "BOMB_PLANT", "tick": 4, "position_known": 1, "x": 560 / 1024, "y": 760 / 1024}
    planted = analyze([empty], [drop, plant])
    checks["plant_uses_only_last_causal_observed_plant"] = (planted["features"]["c4_planted"] == 1 and planted["features"]["c4_seconds_since_plant"] == 3
        and planted["features"]["c4_plant_x"] == 560 / 1024 and analyze([empty], [drop, plant, future]) == planted)
    unknown_plant = analyze([empty], [{"event_type": "BOMB_PLANT", "tick": 4, "position_known": 0}])
    checks["unknown_plant_coordinates_not_invented"] = unknown_plant["features"]["c4_planted"] == 1 and unknown_plant["features"]["c4_plant_position_known"] == 0
    checks["held_and_planted_conflict_explicit"] = analyze([base], [plant])["features"]["c4_conflict"] == 1
    for label, players in [("multiple_carriers_rejected", [base, {**base, "x": 580}]),
                           ("ct_carrier_rejected", [{**base, "side": "CT"}]),
                           ("future_inventory_row_rejected", [{**base, "tick": 11}]),
                           ("previous_inventory_row_rejected", [{**base, "tick": 9}])]:
        try:
            analyze(players, [])
        except ValueError:
            checks[label] = True
        else:
            checks[label] = False
    checks["shared_rounding_matches_replay_tenths"] = analyze([{**base, "x": 560, "y": 760}], [])["features"] == original["features"]
    support = [{**empty, "x": 590}, {**empty, "side": "CT", "x": 620}]
    checks["player_order_does_not_change_predictors"] = analyze([base, *support], [])["features"] == analyze([*reversed(support), base], [])["features"]
    renamed = {**base, "steamid": "999", "name": "ignored", "ct_win": 1}
    checks["identity_and_label_fields_not_used_as_predictors"] = analyze([renamed], [])["features"] == original["features"]
    if not all(checks.values()):
        raise ValueError(f"Causal feature self-check failed: {[name for name, ok in checks.items() if not ok]}")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=SOURCE / "tactical")
    parser.add_argument("--zones", type=Path, default=DEFAULT_ZONES)
    args = parser.parse_args()
    source, out = args.source_dir.resolve(), args.output_dir.resolve()
    if out in {source, (source / "equipment").resolve(), (source / "events").resolve()}:
        parser.error("Tactical outputs must use a separate folder")
    if (out / "feature_manifest.json").exists():
        parser.error("This tactical dataset is already complete/frozen; use a new --output-dir for a separate experiment")
    input_paths = {"equipment_states": source / "equipment" / "position_states.parquet",
                   "player_equipment": source / "equipment" / "player_equipment.parquet",
                   "events": source / "events" / "events.parquet",
                   "event_manifest": source / "events" / "event_manifest.json",
                   "position_demos": source / "position_demos.json", "zones": args.zones.resolve(),
                   "previous_tactical_states": ROOT / "data/position_dataset_70/tactical/position_states.parquet",
                   "previous_c4_observations": ROOT / "data/position_dataset_70/tactical/c4_observations.parquet",
                   "previous_feature_manifest": ROOT / "data/position_dataset_70/tactical/feature_manifest.json"}
    fingerprints = {name: file_hash(path) for name, path in input_paths.items()}
    zones = load_zones(args.zones)
    checks = causal_self_checks(zones)

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise ValueError(name)

    original = pd.read_parquet(input_paths["equipment_states"])
    players = pd.read_parquet(input_paths["player_equipment"])
    events = pd.read_parquet(input_paths["events"])
    base_states = pd.read_parquet(input_paths["previous_tactical_states"])
    old_observed = pd.read_parquet(input_paths["previous_c4_observations"])
    previous_manifest = json.loads(input_paths["previous_feature_manifest"].read_text(encoding="utf-8"))
    check("previous_features_and_geometry_identical", previous_manifest["features"] == TACTICAL_FEATURES
          and previous_manifest["zones_sha256"] == fingerprints["zones"]
          and previous_manifest["states_sha256"] == fingerprints["previous_tactical_states"])
    pd.testing.assert_frame_equal(original.iloc[:len(base_states)], base_states[original.columns], check_exact=True)
    new_original = original.iloc[len(base_states):].reset_index(drop=True)
    new_hashes = set(new_original.demo_sha256)
    infos = json.loads(input_paths["position_demos"].read_text(encoding="utf-8"))
    tick_rates = {item["sha256"]: item["tick_rate"] for item in infos}
    check("fixed_feature_contract_74_plus_26_plus_36", len(TACTICAL_FEATURES) == 136 and len(set(TACTICAL_FEATURES)) == 136
          and TACTICAL_FEATURES[:74] == ENRICHED_POSITION_FEATURES and len(ZONE_FEATURES) == 26 and len(C4_FEATURES) == 36)
    check("no_identity_or_target_predictors", not ({"ct_win", "steamid", "name", "tick", "round", "demo_sha256", "split", "cohort"} & set(TACTICAL_FEATURES)))
    check("hundred_demos_fixed_roles_76_9_15", original.groupby("split").demo_sha256.nunique().to_dict() == {"train": 76, "test": 9, "holdout": 15})
    check("complete_current_source_inventory", players.inventory_known.eq(1).all())
    check("no_duplicate_player_keys", not players.duplicated(["demo_sha256", "tick", "steamid"]).any())
    check("ten_current_players_per_anchor", players.groupby(["demo_sha256", "tick"]).size().eq(10).all() and len(players) == len(original) * 10)
    player_groups = {key: group.to_dict("records") for key, group in players.loc[players.demo_sha256.isin(new_hashes)].groupby(["demo_sha256", "tick"], sort=False)}
    event_groups = {key: group.to_dict("records") for key, group in events.loc[events.demo_sha256.isin(new_hashes)].groupby(["demo_sha256", "round"], sort=False)}
    extra, observations, statuses = [], [], Counter(old_observed.status)
    for index, row in enumerate(new_original.itertuples(index=False), start=1):
        key = (row.demo_sha256, row.tick)
        result = tactical_frame_analysis(player_groups[key], row.elapsed, event_groups[(row.demo_sha256, row.round)],
                                         row.tick, tick_rate=tick_rates[row.demo_sha256], zones=zones)
        extra.append(result["features"])
        c4 = result["metadata"]["c4"]
        statuses[c4["status"]] += 1
        observations.append({"demo_sha256": row.demo_sha256, "round": row.round, "tick": row.tick,
                             "split": row.split, "status": c4["status"], "carrier_id": c4["carrier_id"],
                             "carrier_zone": c4["carrier_zone"], "carrier_x": c4["carrier_x"], "carrier_y": c4["carrier_y"],
                             "drop_position_is_current": False})
        if index % 5000 == 0:
            print(f"Tactical {index}/{len(new_original)} new anchors; prior70 copied exactly", flush=True)
    extras = pd.DataFrame(extra, columns=TACTICAL_EXTRA_FEATURES)
    new_states = pd.concat([new_original, extras], axis=1)
    states = pd.concat([base_states, new_states], ignore_index=True)
    pd.testing.assert_frame_equal(states[original.columns], original, check_exact=True)
    check("old_metadata_labels_roles_order_dtypes_and_74_features_exact", True)
    pd.testing.assert_frame_equal(states.iloc[:len(base_states)], base_states, check_exact=True)
    check("previous_seventy_tactical_rows_order_dtypes_all136features_exact", True)
    check("fresh_ten_and_expansion_twenty_cohorts", states.loc[states.cohort.eq("fresh_holdout_100"), "demo_sha256"].nunique() == 10
          and states.loc[states.cohort.eq("expansion_100_train"), "demo_sha256"].nunique() == 20)

    check("new_features_numeric_finite_and_complete", np.isfinite(states[TACTICAL_EXTRA_FEATURES].to_numpy(float)).all())
    check("same_anchor_count_and_unique_keys", len(states) == len(original) and not states.duplicated(["demo_sha256", "tick"]).any())
    for side in ("ct", "t"):
        check(f"named_regions_plus_other_partition_alive_{side}", states[[f"{side}_tactical_zone_{name}" for name in ZONE_NAMES]].sum(axis=1).eq(states[f"{side}_alive"]).all())
    check("one_carrier_zone_exactly_when_carried", states[[f"c4_carrier_zone_{name}" for name in ZONE_NAMES]].sum(axis=1).eq(states.c4_carried).all())
    current_c4 = players.loc[players.hp.gt(0) & players.side.eq("T") & players.inventory.str.split(",").apply(
        lambda names: any(name.strip().lower().removeprefix("weapon_") == "c4" for name in names))]
    expected_held = current_c4.groupby(["demo_sha256", "tick"]).size().reindex(pd.MultiIndex.from_frame(states[["demo_sha256", "tick"]]), fill_value=0)
    check("carried_flag_independently_matches_current_inventory", np.array_equal(states.c4_carried.to_numpy(), expected_held.to_numpy()))
    check("timers_nonnegative", states[["c4_seconds_since_plant", "c4_seconds_since_drop"]].ge(0).all().all())
    check("no_new_flags_disguise_unknown_as_exact_drop_position", not states.c4_dropped_observed.eq(1).where(states.c4_carried.eq(1) | states.c4_planted.eq(1), False).any())
    check("source_and_region_files_unchanged", all(file_hash(path) == fingerprints[name] for name, path in input_paths.items()))
    check("zones_hash_is_exact_json_file", fingerprints["zones"] == zones_sha256(args.zones))
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / "position_states.parquet.tmp"
    states.to_parquet(temporary, index=False)
    temporary.replace(out / "position_states.parquet")
    new_observed = pd.DataFrame(observations).astype(old_observed.dtypes.to_dict())
    observed = pd.concat([old_observed, new_observed], ignore_index=True)
    pd.testing.assert_frame_equal(observed.iloc[:len(old_observed)], old_observed, check_exact=True)
    observed.to_parquet(out / "c4_observations.parquet", index=False)
    manifest = {"schema_version": TACTICAL_SCHEMA_VERSION, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_dir": str(source), "input_hashes": fingerprints, "zones_sha256": fingerprints["zones"],
                "states_sha256": file_hash(out / "position_states.parquet"), "states": len(states), "demos": int(states.demo_sha256.nunique()),
                "source_features": ENRICHED_POSITION_FEATURES, "zone_features": ZONE_FEATURES, "c4_features": C4_FEATURES,
                "extra_features": TACTICAL_EXTRA_FEATURES, "features": TACTICAL_FEATURES,
                "feature_counts": {"source": 74, "zones": 26, "c4": 36, "combined": 136},
                "columns": list(states), "zone_names": ZONE_NAMES, "c4_status_counts": dict(statuses),
                "policy": {"regions": "fixed manual approximate 2D polygons; first priority match; other explicit; no fitting, heights, navigation or visibility",
                           "coordinates": "only new XY rounded to 0.1 radar pixels in the shared function; features XY/distances divided by1024; HP fraction /100; clocks seconds",
                           "c4_carrier": "exact current living T inventory; duplicate or CT carriers rejected; source IDs only audit/UI metadata",
                           "c4_plant": "only causal BOMB_PLANT events; position_known explicit, seconds since observed event",
                           "c4_drop": "aged last-observed position, never exact current ground position; invalidated by pickup, begin/abort plant, plant or current inventory carrier",
                           "causality": "exact player ticks required when present; only round-local event.tick <= query tick; no filling from another tick",
                           "roles": "76train/9test/15holdout; five old holdout are reused monitoring; ten fresh_holdout_100 remain sealed pending fixed-model evaluation",
                           "previous_seventy": "All prior136features and C4 observations copied exactly; only new30 sources computed with the unchanged shared feature functions",
                           "missing": "unknown/conflict/position-known flags explicit; absent coordinates zero only with their flag off"}}
    write_json(out / "feature_manifest.json", manifest)
    validation = {"status": "passed", "checks": checks, "checks_passed": len(checks), "input_hashes": fingerprints,
                  "zones_sha256": fingerprints["zones"], "states_sha256": manifest["states_sha256"],
                  "states": len(states), "feature_count": 136, "c4_status_counts": dict(statuses)}
    write_json(out / "validation.json", validation)
    write_json(out / "data_validation.json", validation)
    print(json.dumps({"status": "READY", "states": len(states), "features": 136, "checks": len(checks),
                      "zones_sha256": fingerprints["zones"], "c4_status_counts": dict(statuses)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
