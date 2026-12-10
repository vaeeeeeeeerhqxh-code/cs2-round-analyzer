"""Extend an existing position dataset using only a pinned manifest allowlist.

Earlier rows are copied exactly. Only new SHA-256 recordings are decoded;
train/test/holdout roles are assigned by the manifest before extraction.
"""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from awpy import data

from build_position_dataset import SCHEMA, extract

from project_paths import ROOT


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def extract_new(task):
    item, seconds, cache_dir = task
    path = ROOT / "demos" / item["filename"]
    digest = item["expected_sha256"]
    if path.stat().st_size != item["expected_bytes"] or file_hash(path) != digest:
        raise ValueError(f"Source size/SHA mismatch: {path.name}")
    with path.open("rb") as stream:
        if stream.read(8) != b"PBDEMS2\x00":
            raise ValueError(f"Not a CS2 demo: {path.name}")
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    prefix = cache / f"{digest}_v{SCHEMA}_{seconds:g}"
    state_path = Path(f"{prefix}_states.parquet")
    player_path = Path(f"{prefix}_players.parquet")
    info_path = Path(f"{prefix}.json")
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    valid_cache = (state_path.exists() and player_path.exists()
                   and info.get("states_sha256") == file_hash(state_path)
                   and info.get("players_sha256") == file_hash(player_path))
    if valid_cache:
        states, players = pd.read_parquet(state_path), pd.read_parquet(player_path)
        diagnostics = info["diagnostics"]
    else:
        states, players, diagnostics = extract(path, digest, item["split"], seconds,
                                                data.map_data(2000950)["de_mirage"])
        for target, frame in [(state_path, states), (player_path, players)]:
            temporary = target.with_suffix(f".{os.getpid()}.tmp")
            frame.to_parquet(temporary, index=False)
            temporary.replace(target)
        save_json(info_path, {"schema": SCHEMA, "sha256": digest, "interval_seconds": seconds,
                              "states_sha256": file_hash(state_path), "players_sha256": file_hash(player_path),
                              "diagnostics": diagnostics})
    for frame in (states, players):
        frame["demo_filename"] = item["filename"]
        frame["split"] = item["split"]
        frame["cohort"] = item["cohort"]
    metadata = {"file": path.name, "split": item["split"], "sha256": digest,
                "matches_reference": False, "states": len(states), "rounds": int(states["round"].nunique()),
                "skipped_frames": diagnostics["skipped"], "tick_rate": diagnostics["tick_rate"],
                "requested_snapshot_ticks": diagnostics["requested_snapshot_ticks"],
                "missing_snapshot_ticks": diagnostics["missing_snapshot_ticks"],
                "invalid_snapshot_ticks": diagnostics["invalid_snapshot_ticks"],
                "interval_seconds": seconds, "cohort": item["cohort"], "source_url": item["url"]}
    return states, players, metadata


def summary(frame):
    return {"demos": int(frame.demo_sha256.nunique()),
            "rounds": len(frame[["demo_sha256", "round"]].drop_duplicates()), "states": len(frame)}


def validate_complete_stage(base, out):
    """Independent cross-table checks after equipment and event extraction."""
    report = json.loads((out / "data_validation.json").read_text(encoding="utf-8"))
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise ValueError(name)

    states = pd.read_parquet(out / "position_states.parquet")
    enriched = pd.read_parquet(out / "equipment" / "position_states.parquet")
    equipment_info = json.loads((out / "equipment" / "dataset_manifest.json").read_text(encoding="utf-8"))
    equipment_qa = json.loads((out / "equipment" / "data_validation.json").read_text(encoding="utf-8"))
    events = pd.read_parquet(out / "events" / "events.parquet")
    event_info = json.loads((out / "events" / "event_manifest.json").read_text(encoding="utf-8"))
    old_events = pd.read_parquet(base / "events" / "events.parquet")
    old_event_info = json.loads((base / "events" / "event_manifest.json").read_text(encoding="utf-8"))
    old_hashes = set(old_events.demo_sha256)
    check("position_quality_passed", report["status"] == "passed" and all(report["checks"].values()))
    check("equipment_quality_passed", equipment_qa["status"] == "passed" and all(equipment_qa["checks"].values()))
    check("equipment_source_exact_stage_states", equipment_info["source_states_sha256"] == file_hash(out / "position_states.parquet"))
    check("event_source_exact_stage_states", event_info["source_state_dataset_sha256"] == file_hash(out / "position_states.parquet"))
    check("equipment_states_fingerprint", equipment_info["states_sha256"] == file_hash(out / "equipment" / "position_states.parquet"))
    check("equipment_players_fingerprint", equipment_info["players_sha256"] == file_hash(out / "equipment" / "player_equipment.parquet"))
    check("events_fingerprint", event_info["events_sha256"] == file_hash(out / "events" / "events.parquet"))
    pd.testing.assert_frame_equal(enriched[states.columns], states, check_exact=True)
    check("enriched_all_original_anchors_exact", True)
    pd.testing.assert_frame_equal(events.loc[events.demo_sha256.isin(old_hashes)].reset_index(drop=True), old_events, check_exact=True)
    check("old_fifty_event_rows_order_dtypes_exact", True)
    check("old_fifty_event_metadata_exact", event_info["files"][:len(old_event_info["files"])] == old_event_info["files"])
    roles = states[["demo_sha256", "split", "cohort"]].drop_duplicates().set_index("demo_sha256").sort_index()
    event_roles = events[["demo_sha256", "split", "cohort"]].drop_duplicates().set_index("demo_sha256").sort_index()
    pd.testing.assert_frame_equal(event_roles, roles, check_exact=True)
    check("event_roles_exact_train_test_holdout", True)
    round_keys = set(map(tuple, states[["demo_sha256", "round"]].drop_duplicates().to_numpy()))
    starts = events.loc[events.event_type.eq("START")]
    check("one_start_per_state_round", len(starts) == len(round_keys)
          and set(map(tuple, starts[["demo_sha256", "round"]].to_numpy())) == round_keys)
    check("events_exclude_targets_and_terminal_results", not ({"ct_win", "winner", "winner_side", "reason"} & set(events.columns))
          and not events.event_type.str.contains("ROUND_END|WINNER|DEFUSE|EXPLODE", regex=True).any())
    for info in event_info["files"]:
        selected = events.loc[events.demo_sha256.eq(info["sha256"])]
        bounds = pd.DataFrame(info["round_boundaries"])
        joined = selected.merge(bounds, on="round", how="left", validate="many_to_one")
        check(f"causal_round_bounds_{info['sha256']}", joined.start_tick.notna().all()
              and joined.tick.ge(joined.start_tick).all() and joined.tick.lt(joined.end_tick).all()
              and np.allclose(joined.elapsed, (joined.tick - joined.start_tick) / info["tick_rate"], rtol=0, atol=1e-9))
    check("all_base_fingerprints_still_unchanged", all(file_hash(ROOT / name) == digest
          for name, digest in report["base_files_sha256"].items()))
    report["complete_stage_checks"] = checks
    report["equipment_checks_passed"] = len(equipment_qa["checks"])
    report["events_sha256"] = event_info["events_sha256"]
    report["equipment_states_sha256"] = equipment_info["states_sha256"]
    report["complete_stage_validated_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_json(out / "data_validation.json", report)
    collection = json.loads((out / "collection_summary.json").read_text(encoding="utf-8"))
    collection.update({"status": "collected_validated", "equipment_complete": True, "events_complete": True,
                       "events": len(events), "features": {"base_equipment": 49, "position_equipment": 74},
                       "validation_checks_passed": len(report["checks"]) + len(equipment_qa["checks"]) + len(checks),
                       "validation_checks_by_stage": {"positions": len(report["checks"]), "equipment": len(equipment_qa["checks"]),
                                                       "complete_stage": len(checks)}})
    save_json(out / "collection_summary.json", collection)
    print(json.dumps({"status": "READY", "total": collection["total"], "by_split": collection["by_split"],
                      "events": len(events), "checks": collection["validation_checks_by_stage"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=ROOT / "data" / "position_dataset_50")
    parser.add_argument("--sources", type=Path, default=ROOT / "data" / "position_dataset_70" / "demo_sources.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "position_dataset_70")
    parser.add_argument("--expected-new", type=int, default=20)
    parser.add_argument("--expected-new-holdout", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--workers", type=int, choices=[1, 2], default=2)
    parser.add_argument("--validate-enriched", action="store_true", help="Validate completed equipment/events without decoding demos")
    args = parser.parse_args()
    base, out = args.base_dir.resolve(), args.output_dir.resolve()
    if base == out or args.seconds != 5.0:
        parser.error("Use a separate output stage and preserve the 5-second anchor interval")
    if args.validate_enriched:
        validate_complete_stage(base, out)
        return
    out.mkdir(parents=True, exist_ok=True)
    prior_paths = [base / filename for filename in ["position_states.parquet", "player_positions.parquet", "position_demos.json",
                   "events/events.parquet", "events/event_manifest.json", "equipment/position_states.parquet",
                   "equipment/player_equipment.parquet", "equipment/dataset_manifest.json"]]
    fingerprints = {str(path.relative_to(ROOT)): file_hash(path) for path in prior_paths}
    old_states = pd.read_parquet(base / "position_states.parquet")
    old_players = pd.read_parquet(base / "player_positions.parquet")
    old_files = json.loads((base / "position_demos.json").read_text(encoding="utf-8"))
    source = json.loads(args.sources.read_text(encoding="utf-8"))
    items = source["demos"]
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise ValueError(name)

    check("manifest_unique_hashes", len({item["expected_sha256"] for item in items}) == len(items))
    check("manifest_unique_filenames", len({item["filename"] for item in items}) == len(items))
    old_hashes = set(old_states.demo_sha256)
    old_by_hash = {item["sha256"]: item for item in old_files}
    check("base_metadata_has_one_row_per_demo", len(old_by_hash) == len(old_files) == len(old_hashes)
          and set(old_by_hash) == old_hashes)
    check("base_has_fifty_demos_and_nine_monitoring_test", len(old_hashes) == 50
          and old_states.loc[old_states.split.eq("test"), "demo_sha256"].nunique() == 9
          and old_states.loc[old_states.split.eq("train"), "demo_sha256"].nunique() == 41)
    for item in items:
        check(f"safe_filename_{item['filename']}", Path(item["filename"]).name == item["filename"] and item["filename"].endswith(".dem"))
        if item["expected_sha256"] in old_hashes:
            previous = old_by_hash[item["expected_sha256"]]
            check(f"existing_role_identity_{item['filename']}", item["filename"] == previous["file"]
                  and item["split"] == previous["split"] and item["cohort"] == previous["cohort"])
    new_items = sorted([item for item in items if item["expected_sha256"] not in old_hashes], key=lambda item: item["filename"])
    check("expected_new_allowlist_count", len(new_items) == args.expected_new)
    check("new_filenames_do_not_alias_base", not ({item["filename"] for item in new_items} & set(old_states.demo_filename)))
    check("new_roles_preassigned_train_or_holdout", all(item["split"] in {"train", "holdout"} for item in new_items))
    check("new_holdout_count_preassigned", sum(item["split"] == "holdout" for item in new_items) == args.expected_new_holdout)
    check("new_cohorts_preassigned", all(item["cohort"] == ("fresh_holdout_70" if item["split"] == "holdout" else "expansion_70_train") for item in new_items))
    tables, raw_tables, files = [old_states], [old_players], list(old_files)
    tasks = [(item, args.seconds, str(out / "position_cache")) for item in new_items]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (states, players, metadata) in enumerate(pool.map(extract_new, tasks), start=1):
            for frame, previous in [(states, old_states), (players, old_players)]:
                check(f"schema_{metadata['file']}_{len(previous.columns)}", set(frame.columns) == set(previous.columns))
                frame = frame[list(previous.columns)]
                for name in previous:
                    frame[name] = frame[name].astype(previous[name].dtype)
                (tables if previous is old_states else raw_tables).append(frame)
            files.append(metadata)
            print(f"Position {index}/{len(tasks)} {metadata['file']}: {metadata['states']} states ({metadata['split']})", flush=True)
    states, players = pd.concat(tables, ignore_index=True), pd.concat(raw_tables, ignore_index=True)
    pd.testing.assert_frame_equal(states.iloc[:len(old_states)], old_states, check_exact=True)
    pd.testing.assert_frame_equal(players.iloc[:len(old_players)], old_players, check_exact=True)
    check("base_rows_values_order_dtypes_exact", True)
    for split in old_states.split.unique():
        pd.testing.assert_frame_equal(states.loc[states.split.eq(split) & states.demo_sha256.isin(old_hashes)].reset_index(drop=True),
                                      old_states.loc[old_states.split.eq(split)].reset_index(drop=True), check_exact=True)
    check("previous_train_test_anchors_exact", True)
    check("expected_total_demos", states.demo_sha256.nunique() == len(old_hashes) + args.expected_new == len(files))
    check("unique_state_keys", not states.duplicated(["demo_sha256", "tick"]).any())
    check("unique_player_keys", not players.duplicated(["demo_sha256", "tick", "steamid"]).any())
    check("whole_demo_split", states.groupby("demo_sha256").split.nunique().eq(1).all())
    check("whole_demo_cohort", states.groupby("demo_sha256").cohort.nunique().eq(1).all())
    check("whole_round_target", states.groupby(["demo_sha256", "round"]).ct_win.nunique().eq(1).all())
    check("binary_targets", states.ct_win.isin([0, 1]).all())
    check("finite_state_features", np.isfinite(states.select_dtypes(include="number").to_numpy(float)).all())
    check("finite_player_features", np.isfinite(players.select_dtypes(include="number").to_numpy(float)).all())
    check("no_null_states_players", not states.isna().any().any() and not players.isna().any().any())
    state_index = pd.MultiIndex.from_frame(states[["demo_sha256", "tick"]])
    counts = players.groupby(["demo_sha256", "tick"])
    check("exactly_ten_unique_players_each_anchor", counts.size().reindex(state_index).eq(10).all()
          and counts.steamid.nunique().reindex(state_index).eq(10).all() and len(players) == 10 * len(states))
    check("exactly_five_players_each_side", players.groupby(["demo_sha256", "tick", "side"]).size().eq(5).all())
    check("same_ten_player_roster_within_round", players.groupby(["demo_sha256", "round"]).steamid.nunique().eq(10).all())
    check("same_side_for_each_round_player", players.groupby(["demo_sha256", "round", "steamid"]).side.nunique().eq(1).all())
    check("player_hp_range", players.hp.between(0, 100).all())
    native_alive = players.assign(alive=players.hp.gt(0)).groupby(["demo_sha256", "tick", "side"]).alive.sum()
    indexed = states.set_index(["demo_sha256", "tick"])
    for side, prefix in [("CT", "ct"), ("T", "t")]:
        check(f"alive_count_matches_players_{prefix}", indexed[f"{prefix}_alive"].eq(native_alive.xs(side, level="side").reindex(indexed.index)).all())
    role_counts = states.groupby("split").demo_sha256.nunique().to_dict()
    check("roles_fifty_six_train_nine_test_five_fresh_holdout", role_counts == {"train": 56, "test": 9, "holdout": 5})
    matching = players[["demo_sha256", "tick", "round", "split", "cohort"]].drop_duplicates().merge(
        states[["demo_sha256", "tick", "round", "split", "cohort"]], how="outer", indicator=True)
    check("player_state_identity_and_roles", matching._merge.eq("both").all())
    for item in files:
        digest = item["sha256"]
        observed = set(states.loc[states.demo_sha256.eq(digest), "tick"].astype(int))
        requested = set(item["requested_snapshot_ticks"])
        missing = set(item["missing_snapshot_ticks"])
        invalid = set(item["invalid_snapshot_ticks"])
        check(f"requested_tick_accounting_{digest}", observed == requested - missing - invalid and not observed & (missing | invalid))
    check("base_source_files_unchanged", all(file_hash(ROOT / name) == digest for name, digest in fingerprints.items()))
    for filename, frame in [("position_states.parquet", states), ("player_positions.parquet", players)]:
        temporary = out / (filename + ".tmp")
        frame.to_parquet(temporary, index=False)
        temporary.replace(out / filename)
    save_json(out / "position_demos.json", files)
    report = {"status": "passed", "checks": checks, "base_files_sha256": fingerprints,
              "source_manifest_sha256": file_hash(args.sources), "states_sha256": file_hash(out / "position_states.parquet"),
              "players_sha256": file_hash(out / "player_positions.parquet"), "base": summary(old_states),
              "new": summary(states.iloc[len(old_states):]), "total": summary(states), "player_rows": len(players)}
    save_json(out / "data_validation.json", report)
    collection = {"status": "positions_collected_validated", "validated_at_utc": datetime.now(timezone.utc).isoformat(),
                  "previous_dataset_demos": len(old_hashes), "total": summary(states), "new": report["new"], "player_rows": len(players),
                  "by_split": {str(key): summary(group) for key, group in states.groupby("split")},
                  "by_cohort": {str(key): summary(group) for key, group in states.groupby("cohort")},
                  "training_performed": False, "previous_test_demos_unchanged": True,
                  "new_download_bytes": sum(item["expected_bytes"] for item in new_items), "source_revision": source.get("revision"),
                  "sampling": {"requested_snapshots": sum(len(item["requested_snapshot_ticks"]) for item in files),
                               "complete_snapshots": len(states), "missing_snapshots": sum(len(item["missing_snapshot_ticks"]) for item in files),
                               "invalid_snapshots": sum(len(item["invalid_snapshot_ticks"]) for item in files)},
                  "validation_checks_passed": len(checks), "policy": "Only manifest new SHA allowlist decoded; base50 exact rows copied; fresh holdout not training data"}
    save_json(out / "collection_summary.json", collection)
    print(json.dumps(collection, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
