"""Enrich existing prediction anchors with current held equipment.

No original tables, models or results are replaced. Native snapshots are read
at the exact existing prediction ticks and matched to the original player IDs.
"""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from awpy import Demo

from equipment_features import (EQUIPMENT_FEATURES, PLAYER_COUNT_FIELDS, PLAYER_EQUIPMENT_FIELDS,
                                 NON_GUN_ITEMS, SCHEMA_VERSION, UTILITY_FIELDS, WEAPON_CLASSES,
                                 equipment_frame_features, normalized_weapon, player_equipment)

from project_paths import ROOT
SOURCE = ROOT / "data" / "position_dataset_50"
CACHE = ROOT / "data" / "equipment_cache"


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract_player_equipment(demo, ticks, rosters=None):
    """Native current equipment at exact ticks; caller can enforce a roster.

    Returns pandas rows tick/steamid(str)/side(CT,T,?)/hp plus fields declared
    in PLAYER_EQUIPMENT_FIELDS. With rosters=None, coaches/observers may be
    present and the caller MUST filter them. rosters maps tick to IDs.
    """
    rows = []
    for snapshot in demo.snapshots(ticks=sorted(set(map(int, ticks)))).iter_rows(named=True):
        steamid = str(snapshot["steamid"] or "")
        tick = int(snapshot["tick"])
        if rosters is not None and steamid not in rosters.get(tick, set()):
            continue
        hp = int(snapshot["health"] or 0)
        if hp > 0 and any(snapshot[field] is None for field in ["armor", "has_helmet", *UTILITY_FIELDS]):
            raise ValueError(f"Missing current equipment on a living player: {tick}/{steamid}")
        rows.append({"tick": tick, "steamid": steamid,
                     "side": {"counter-terrorist": "CT", "terrorist": "T"}.get(snapshot["side"], "?"),
                     "hp": hp, **player_equipment(snapshot)})
    return pd.DataFrame(rows, columns=["tick", "steamid", "side", "hp", *PLAYER_EQUIPMENT_FIELDS])


def extract_one(task):
    item, source_state_sha, source_player_sha, *paths = task
    source = Path(paths[0]) if paths else SOURCE
    name, digest = item["file"], item["sha256"]
    if Path(name).name != name or not name.endswith(".dem"):
        raise ValueError("Invalid demo filename")
    path = ROOT / "demos" / name
    if file_hash(path) != digest:
        raise ValueError(f"Demo SHA mismatch: {name}")
    CACHE.mkdir(parents=True, exist_ok=True)
    prefix = CACHE / f"{digest}_v{SCHEMA_VERSION}"
    table_path, info_path = Path(f"{prefix}.parquet"), Path(f"{prefix}.json")
    if table_path.exists() and info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if (info.get("state_source_sha256") == source_state_sha
                and info.get("player_source_sha256") == source_player_sha
                and info.get("table_sha256") == file_hash(table_path)):
            return str(table_path), info
    started = time.monotonic()
    states = pd.read_parquet(source / "position_states.parquet", filters=[("demo_sha256", "==", digest)])
    original = pd.read_parquet(source / "player_positions.parquet", filters=[("demo_sha256", "==", digest)])
    ticks = sorted(states.tick.unique())
    rosters = {int(tick): set(group.steamid.astype(str)) for tick, group in original.groupby("tick")}
    # Version 1 already captured the native inventory/armor/utility, but did
    # not recognize the native "incendiary" item alias. Reclassify those raw
    # observations with the new function instead of decoding 50 demos again.
    old_table_path = CACHE / f"{digest}_v1.parquet"
    old_info_path = CACHE / f"{digest}_v1.json"
    old_info = json.loads(old_info_path.read_text(encoding="utf-8")) if old_info_path.exists() else {}
    use_native_cache = (old_table_path.exists() and old_info.get("state_source_sha256") == source_state_sha
                        and old_info.get("player_source_sha256") == source_player_sha
                        and file_hash(old_table_path) == old_info.get("table_sha256"))
    if use_native_cache:
        native = pd.read_parquet(old_table_path, columns=["tick", "steamid", "side", "hp", *PLAYER_EQUIPMENT_FIELDS])
        records = []
        for row in native.to_dict("records"):
            source = {**row, "has_helmet": row["helmet"],
                      "inventory": row["inventory"] if row["inventory_known"] else None}
            records.append({key: row[key] for key in ["tick", "steamid", "side", "hp"]} | player_equipment(source))
        current = pd.DataFrame(records)
        tick_rate = old_info["tick_rate"]
    else:
        demo = Demo(path)
        if demo.header["map_name"] != "de_mirage":
            raise ValueError(f"Wrong map: {name}")
        current = extract_player_equipment(demo, ticks, rosters)
        tick_rate = float(demo.tick_rate)
    if current.duplicated(["tick", "steamid"]).any():
        raise ValueError(f"Duplicate equipment row: {name}")
    merged = original.merge(current, on=["tick", "steamid"], how="left", suffixes=("", "_native"),
                            validate="one_to_one", indicator=True)
    if not merged._merge.eq("both").all():
        raise ValueError(f"Missing exact player/tick equipment: {name}")
    if not (merged.hp.eq(merged.hp_native).all() and merged.side.eq(merged.side_native).all()):
        raise ValueError(f"Equipment snapshot differs from original health/side: {name}")
    merged = merged[[*original.columns, *PLAYER_EQUIPMENT_FIELDS]]
    feature_rows = []
    for tick, group in merged.groupby("tick", sort=False):
        if len(group) != 10 or group.steamid.nunique() != 10:
            raise ValueError(f"Incomplete original roster at {name}/{tick}")
        feature_rows.append({"demo_sha256": digest, "tick": int(tick),
                             **equipment_frame_features(group.to_dict("records"))})
    extras = pd.DataFrame(feature_rows)
    # Store raw and state features together in one per-demo cache, with the
    # per-state aggregates repeated on the ten source players for easy reuse.
    table = merged.merge(extras, on=["demo_sha256", "tick"], how="left", validate="many_to_one")
    info = {"file": name, "sha256": digest, "split": item["split"],
            "states": len(states), "player_rows": len(merged), "tick_rate": float(tick_rate),
            "state_source_sha256": source_state_sha, "player_source_sha256": source_player_sha,
            "missing_alive_inventory": int(((merged.hp > 0) & merged.inventory_known.eq(0)).sum()),
            "unknown_weapon_counts_alive": int(merged.loc[merged.hp > 0, "weapon_unknown"].sum()),
            "elapsed_seconds": time.monotonic() - started,
            "native_cache_reclassified_from_schema": 1 if use_native_cache else None}
    temporary = table_path.with_suffix(f".{os.getpid()}.tmp")
    table.to_parquet(temporary, index=False)
    temporary.replace(table_path)
    info["table_sha256"] = file_hash(table_path)
    temporary_info = info_path.with_suffix(f".{os.getpid()}.tmp")
    temporary_info.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_info.replace(info_path)
    return str(table_path), info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=SOURCE / "equipment")
    parser.add_argument("--source-dir", type=Path, default=SOURCE)
    parser.add_argument("--base-dir", type=Path,
                        help="Reuse exact equipment rows from an earlier position dataset")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--demo-limit", type=int)
    args = parser.parse_args()
    if args.workers < 1 or args.demo_limit is not None and args.demo_limit < 1:
        parser.error("Positive workers/demo-limit required")
    source = args.source_dir.resolve()
    if source != SOURCE.resolve() and args.output_dir.resolve() == (SOURCE / "equipment").resolve():
        parser.error("A custom --source-dir requires a separate --output-dir")
    state_sha, player_sha = file_hash(source / "position_states.parquet"), file_hash(source / "player_positions.parquet")
    items = json.loads((source / "position_demos.json").read_text(encoding="utf-8"))
    if args.demo_limit:
        items = items[:args.demo_limit]
    tables, files = [], []
    base_states = base_players = None
    if args.base_dir:
        base = args.base_dir.resolve()
        base_states = pd.read_parquet(base / "equipment" / "position_states.parquet")
        base_players = pd.read_parquet(base / "equipment" / "player_equipment.parquet")
        base_manifest = json.loads((base / "equipment" / "dataset_manifest.json").read_text(encoding="utf-8"))
        if (base_manifest["schema_version"] != SCHEMA_VERSION
                or file_hash(base / "equipment" / "position_states.parquet") != base_manifest["states_sha256"]
                or file_hash(base / "equipment" / "player_equipment.parquet") != base_manifest["players_sha256"]):
            raise ValueError("Unverified base equipment schema/hash")
        selected_hashes = {item["sha256"] for item in items}
        if not set(base_states.demo_sha256) <= selected_hashes:
            raise ValueError("Base equipment demos absent from new stage")
        extras = base_states[["demo_sha256", "tick", *EQUIPMENT_FEATURES]]
        tables.append(base_players.merge(extras, on=["demo_sha256", "tick"], validate="many_to_one"))
        files.extend(base_manifest["files"])
    reused = set() if base_states is None else set(base_states.demo_sha256)
    tasks = [(item, state_sha, player_sha, str(source)) for item in items if item["sha256"] not in reused]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (path, info) in enumerate(pool.map(extract_one, tasks), start=1):
            tables.append(pd.read_parquet(path))
            files.append(info)
            print(f"Equipment extracted {index}/{len(tasks)}: {info['file']}: {info['states']} states; reused {len(reused)} demos", flush=True)
    raw = pd.concat(tables, ignore_index=True)
    hashes = set(raw.demo_sha256)
    original_states = pd.read_parquet(source / "position_states.parquet")
    original_players = pd.read_parquet(source / "player_positions.parquet")
    original_states = original_states.loc[original_states.demo_sha256.isin(hashes)].copy()
    original_players = original_players.loc[original_players.demo_sha256.isin(hashes)].copy()
    extra_states = raw[["demo_sha256", "tick", *EQUIPMENT_FEATURES]].drop_duplicates(["demo_sha256", "tick"])
    states = original_states.merge(extra_states, on=["demo_sha256", "tick"], how="left", validate="one_to_one")
    players = raw[[*original_players.columns, *PLAYER_EQUIPMENT_FIELDS]].copy()
    # Preserve source row ordering, datatypes and exact source values.
    players = original_players[["demo_sha256", "tick", "steamid"]].merge(
        players, on=["demo_sha256", "tick", "steamid"], how="left", validate="one_to_one")
    players = players[[*original_players.columns, *PLAYER_EQUIPMENT_FIELDS]]
    for name in original_players:
        players[name] = players[name].astype(original_players[name].dtype)
    for name in original_states:
        states[name] = states[name].astype(original_states[name].dtype)
    checks = {}
    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise ValueError(name)
    pd.testing.assert_frame_equal(states[original_states.columns], original_states.reset_index(drop=True), check_exact=True)
    check("source_state_values_order_dtypes_exact", True)
    pd.testing.assert_frame_equal(players[original_players.columns], original_players.reset_index(drop=True), check_exact=True)
    check("source_player_values_order_dtypes_exact", True)
    check("original_state_file_sha_unchanged", file_hash(source / "position_states.parquet") == state_sha)
    check("original_player_file_sha_unchanged", file_hash(source / "player_positions.parquet") == player_sha)
    check("forty_new_numeric_features", len(EQUIPMENT_FEATURES) == 40 and np.isfinite(states[EQUIPMENT_FEATURES].to_numpy(float)).all())
    check("no_missing_equipment", not players[PLAYER_EQUIPMENT_FIELDS].isna().any().any())
    check("same_anchor_count", len(states) == len(original_states))
    check("ten_players_per_anchor", len(players) == 10 * len(states) and players.groupby(["demo_sha256", "tick"]).size().eq(10).all())
    check("unique_player_keys", not players.duplicated(["demo_sha256", "tick", "steamid"]).any())
    check("armor_range", players.armor.between(0, 100).all())
    check("count_fields_nonnegative", players[PLAYER_COUNT_FIELDS].ge(0).all().all())
    check("counts_are_integer", np.equal(players[PLAYER_COUNT_FIELDS].to_numpy(float), np.floor(players[PLAYER_COUNT_FIELDS].to_numpy(float))).all())
    check("all_columns_numeric_except_declared_strings", states[EQUIPMENT_FEATURES].dtypes.apply(lambda d: d.kind in "iufb").all())
    check("whole_demo_roles", states.groupby("demo_sha256").split.nunique().eq(1).all())
    check("test_anchors_exact", states.loc[states.split.eq("test"), list(original_states.columns)].equals(original_states.loc[original_states.split.eq("test")]))
    if base_states is not None:
        pd.testing.assert_frame_equal(states.loc[states.demo_sha256.isin(reused)].reset_index(drop=True), base_states, check_exact=True)
        pd.testing.assert_frame_equal(players.loc[players.demo_sha256.isin(reused)].reset_index(drop=True), base_players, check_exact=True)
        check("base_equipment_rows_values_order_dtypes_exact", True)
    if not args.demo_limit and source == SOURCE.resolve():
        check("fifty_demos", states.demo_sha256.nunique() == 50)
        check("forty_one_train_nine_test", states.loc[states.split.eq("train"), "demo_sha256"].nunique() == 41 and states.loc[states.split.eq("test"), "demo_sha256"].nunique() == 9)
        check("anchors_20272_players_202720", len(states) == 20272 and len(players) == 202720)
        check("test_anchors_3948", states.split.eq("test").sum() == 3948)
    # Independent sums / bins check every enriched state against native players.
    live = players.loc[players.hp > 0]
    indexed = states.set_index(["demo_sha256", "tick"])
    for side, prefix in [("CT", "ct"), ("T", "t")]:
        team = live.loc[live.side.eq(side)]
        sums = team.groupby(["demo_sha256", "tick"])[["armor", *PLAYER_COUNT_FIELDS]].sum().reindex(indexed.index, fill_value=0)
        for name in ["armor", *PLAYER_COUNT_FIELDS]:
            check(f"native_alive_sum_{prefix}_{name}", indexed[f"{prefix}_{name}"].eq(sums[name]).all())
        helmets = team.groupby(["demo_sha256", "tick"]).helmet.sum().reindex(indexed.index, fill_value=0)
        check(f"native_alive_helmets_{prefix}", indexed[f"{prefix}_helmets"].eq(helmets).all())
        bins = indexed[[f"{prefix}_armor_{low}_{high}" for low, high in [(0, 24), (25, 49), (50, 74), (75, 100)]]].sum(axis=1)
        check(f"armor_bins_sum_to_alive_{prefix}", bins.eq(indexed[f"{prefix}_alive"]).all())
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    states.to_parquet(out / "position_states.parquet", index=False)
    players.to_parquet(out / "player_equipment.parquet", index=False)
    manifest = {"schema_version": SCHEMA_VERSION, "source_states_sha256": state_sha,
                "source_players_sha256": player_sha, "states_sha256": file_hash(out / "position_states.parquet"),
                "players_sha256": file_hash(out / "player_equipment.parquet"), "demos": len(files),
                "states": len(states), "player_rows": len(players), "features_added": EQUIPMENT_FEATURES,
                "feature_counts": {"base": 49, "positions": 74},
                "policy": {"clock": "exact original prediction tick, no forward/backward filling",
                           "players": "exact source roster keyed by demo SHA, tick and SteamID; dead players retained, excluded from aggregates",
                           "inventory": "complete held inventory classified by explicit weapon families, native grenade quantities",
                           "unknown": "unknown names/incomplete full inventory counted explicitly; missing live armor/utility is rejected",
                           "labels": "original labels, splits, cohorts and anchors unchanged"}, "files": files}
    alive = players.loc[players.hp > 0]
    known_weapons = set().union(*WEAPON_CLASSES.values())
    unknown_names = {}
    for inventory in alive.loc[alive.weapon_unknown.gt(0) & alive.inventory_known.eq(1), "inventory"]:
        for token in inventory.split(","):
            token = normalized_weapon(token)
            if token and token not in known_weapons and token not in NON_GUN_ITEMS and "knife" not in token and "bayonet" not in token:
                unknown_names[token] = unknown_names.get(token, 0) + 1
    examples = alive.loc[alive.primary_weapon.ne("")].drop_duplicates("primary_weapon").head(3)
    manifest["diagnostics"] = {
        "missing_live_armor_helmet_or_grenades": 0,
        "missing_live_full_inventory": int(alive.inventory_known.eq(0).sum()),
        "unknown_weapon_count_alive": int(alive.weapon_unknown.sum()),
        "unknown_weapon_name_counts": unknown_names,
        "feature_min_max": {name: {"min": int(states[name].min()), "max": int(states[name].max())} for name in EQUIPMENT_FEATURES},
        "inventory_examples": examples[["primary_weapon", "secondary_weapon", "inventory", *PLAYER_COUNT_FIELDS]].to_dict("records"),
    }
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    report = {"status": "passed", "checks": checks, "states": len(states), "player_rows": len(players),
              "features_added": 40, "source_states_sha256": state_sha, "source_players_sha256": player_sha,
              "states_sha256": manifest["states_sha256"], "players_sha256": manifest["players_sha256"]}
    (out / "data_validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "demos": len(files), "states": len(states), "player_rows": len(players),
                      "features_added": 40, "checks": len(checks)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
