"""Извлечь причинно доступные события на существующих раундах и снимках.

Запуск: python extract_event_dataset.py
Не обучает модель и не меняет прежние таблицы/модели. Кеш зависит от SHA-256
демки, версии схемы и набора состояний. В v1 нет отдельных выстрелов и END-
событий дыма/огня: last-seen endpoint не равен наблюдавшемуся завершению.
"""

import argparse
import bisect
import hashlib
import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from awpy import Demo, data

from event_schema import (EVENT_COLUMNS, EVENT_DTYPES, EVENT_SCHEMA_VERSION,
                          EVENT_TYPES, GRENADE_WEAPONS, MAP_ASSET_VERSION,
                          normalize_weapon)

from project_paths import ROOT
DATA = ROOT / "data" / "position_dataset_50"
CACHE = ROOT / "data" / "event_cache"
PRIORITY = {name: index for index, name in enumerate([
    "START", "GRENADE_THROW", "SMOKE_START", "FIRE_START", "DAMAGE",
    "BLIND", "KILL", "BOMB_DROP", "BOMB_PICKUP", "BOMB_BEGIN_PLANT",
    "BOMB_ABORT_PLANT", "BOMB_PLANT",
])}


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def coordinate(row, meta, prefix=""):
    x, y = row.get(prefix + "x"), row.get(prefix + "y")
    if x is None or y is None or not math.isfinite(x) or not math.isfinite(y):
        return 0.0, 0.0, 0
    # Same calibration as position_features/build_position_dataset; preserve
    # positions outside the radar instead of confusing clipping with movement.
    return ((float(x) - meta["pos_x"]) / meta["scale"] / 1024,
            (meta["pos_y"] - float(y)) / meta["scale"] / 1024, 1)


def extract_one(task, demo=None):
    item, round_numbers, dataset_hash, *local_paths = task
    # A user import keeps its source and event cache separate from research data.
    path = Path(local_paths[0]) if local_paths else ROOT / "demos" / item["file"]
    cache = Path(local_paths[1]) if len(local_paths) > 1 else CACHE
    if path.name != item["file"] or path.suffix.lower() != ".dem":
        raise ValueError("Недопустимое имя демки")
    if file_hash(path) != item["sha256"]:
        raise ValueError(f"SHA-256 не совпал: {path.name}")
    cache.mkdir(parents=True, exist_ok=True)
    prefix = cache / f"{item['sha256']}_v{EVENT_SCHEMA_VERSION}"
    table_path, info_path = Path(str(prefix) + ".parquet"), Path(str(prefix) + ".json")
    if table_path.exists() and info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if (info.get("source_state_dataset_sha256") == dataset_hash
                and info.get("round_numbers") == round_numbers
                and file_hash(table_path) == info.get("events_sha256")):
            return str(table_path), info
    started = time.monotonic()
    demo = demo if demo is not None else Demo(path)
    if demo.header["map_name"] != "de_mirage":
        raise ValueError(f"Не Mirage: {path.name}")
    meta = data.map_data(MAP_ASSET_VERSION)["de_mirage"]
    rounds = demo.rounds.filter(pl.col("round_num").is_in(round_numbers)).sort("freeze_end_tick").to_dicts()
    if (len(rounds) != len(round_numbers) or any(r["freeze_end_tick"] is None
            or r["end_tick"] <= r["freeze_end_tick"] or r["is_knife_round"] for r in rounds)):
        raise ValueError(f"Раунды не совпали с таблицей состояний: {path.name}")
    starts = [int(r["freeze_end_tick"]) for r in rounds]
    snapshots = demo.snapshots(ticks=starts)
    rosters = {}
    for rnd in rounds:
        alive = snapshots.filter(pl.col("tick") == rnd["freeze_end_tick"], pl.col("health") > 0)
        roster = {}
        for side, first_slot in [("counter-terrorist", 1), ("terrorist", 6)]:
            ids = sorted(alive.filter(pl.col("side") == side)["steamid"].drop_nulls().unique().to_list())
            if len(ids) != 5:
                raise ValueError(f"Нет состава 5+5: {path.name}, раунд {rnd['round_num']}")
            roster.update({steamid: first_slot + i for i, steamid in enumerate(ids)})
        if len(roster) != 10:
            raise ValueError(f"Состав не уникален: {path.name}")
        rosters[int(rnd["round_num"])] = roster

    demo.load("kills", "damages", "shots", "blinds", "bomb")
    demo.load("smokes", "fires")
    rows, diagnostics = [], Counter()
    base = {"demo_filename": path.name, "demo_sha256": item["sha256"],
            "split": item["split"], "cohort": item["cohort"]}

    def add(kind, tick, source, actor_key=None, target_key=None, position_prefix="",
            weapon="", grenade="", damage=0.0, headshot=False):
        if tick is None:
            diagnostics["missing_tick"] += 1
            return
        tick = int(tick)
        index = bisect.bisect_right(starts, tick) - 1
        if index < 0 or tick >= int(rounds[index]["end_tick"]):
            diagnostics["outside_active_round"] += 1
            return
        rnd = rounds[index]
        roster = rosters[int(rnd["round_num"])]
        actor_id = source.get(actor_key) if actor_key else None
        target_id = source.get(target_key) if target_key else None
        if actor_key and actor_id not in (None, 0) and actor_id not in roster:
            diagnostics["non_roster_actor"] += 1
            return
        if target_key and target_id not in roster:
            diagnostics["non_roster_or_unresolved_target"] += 1
            return
        actor, target = roster.get(actor_id, 0), roster.get(target_id, 0)
        x, y, known = coordinate(source, meta, position_prefix)
        tx, ty, target_known = coordinate(source, meta, "victim_") if target_key else (0.0, 0.0, 0)
        if not known and kind != "START":
            diagnostics["unknown_event_position"] += 1
        if target_key and not target_known:
            diagnostics["unknown_target_position"] += 1
        damage = float(damage or 0)
        if not math.isfinite(damage) or damage < 0:
            diagnostics["invalid_damage"] += 1
            return
        rows.append({**base, "round": int(rnd["round_num"]), "tick": tick,
            "event_type": kind, "actor_slot": actor, "target_slot": target,
            "side": 0 if actor == 0 else 1 if actor <= 5 else 2,
            "weapon": normalize_weapon(weapon), "grenade": grenade,
            "x": x, "y": y, "position_known": known,
            "target_x": tx, "target_y": ty, "target_position_known": target_known,
            "damage": damage, "headshot": int(bool(headshot)),
            "elapsed": (tick - int(rnd["freeze_end_tick"])) / float(demo.tick_rate),
            "_priority": PRIORITY[kind], "_source_index": len(rows)})

    for rnd in rounds:
        add("START", rnd["freeze_end_tick"], {})
    for source_name, kind in [("kills", "KILL"), ("damages", "DAMAGE"), ("blinds", "BLIND")]:
        for row in getattr(demo, source_name).iter_rows(named=True):
            weapon = "flashbang" if kind == "BLIND" else row.get("weapon", "")
            add(kind, row["tick"], row, "attacker_steamid", "victim_steamid", "attacker_",
                weapon=weapon, grenade=GRENADE_WEAPONS.get(normalize_weapon(weapon), ""),
                damage=row.get("dmg_health", 0) if kind == "DAMAGE" else 0,
                headshot=row.get("headshot", False) if kind == "KILL" else False)
    for row in demo.shots.iter_rows(named=True):
        weapon = normalize_weapon(row.get("weapon"))
        if weapon in GRENADE_WEAPONS:
            add("GRENADE_THROW", row["tick"], row, "steamid", weapon=weapon,
                grenade=GRENADE_WEAPONS[weapon])
    for source_name, kind, fallback_weapon, grenade in [
        ("smokes", "SMOKE_START", "smokegrenade", "smoke"),
        ("fires", "FIRE_START", "inferno", "fire"),
    ]:
        for row in getattr(demo, source_name).iter_rows(named=True):
            add(kind, row["start_tick"], row, "thrower_steamid",
                weapon=row.get("type") or fallback_weapon, grenade=grenade)
    bomb_types = {"drop": "BOMB_DROP", "pickup": "BOMB_PICKUP",
                  "finish_plant": "BOMB_PLANT", "start_plant": "BOMB_BEGIN_PLANT",
                  "interrupt_plant": "BOMB_ABORT_PLANT"}
    for row in demo.bomb.iter_rows(named=True):
        if row["event"] in bomb_types:
            add(bomb_types[row["event"]], row["tick"], row, "steamid", weapon="c4")

    frame = pd.DataFrame(rows).sort_values(
        ["demo_sha256", "round", "tick", "_priority", "_source_index"], kind="stable")
    frame = frame[EVENT_COLUMNS].astype(EVENT_DTYPES).reset_index(drop=True)
    validate_events(frame, round_numbers)
    temp = table_path.with_suffix(".parquet.tmp")
    frame.to_parquet(temp, index=False)
    temp.replace(table_path)
    info = {"file": path.name, "sha256": item["sha256"], "split": item["split"],
            "cohort": item["cohort"], "events": len(frame), "rounds": len(round_numbers),
            "round_numbers": round_numbers, "tick_rate": float(demo.tick_rate),
            "round_boundaries": [{"round": int(r["round_num"]), "start_tick": int(r["freeze_end_tick"]),
                                  "end_tick": int(r["end_tick"])} for r in rounds],
            "event_types": {str(k): int(v) for k, v in frame.event_type.value_counts().items()},
            "diagnostics": dict(diagnostics), "extraction_seconds": time.monotonic() - started,
            "source_state_dataset_sha256": dataset_hash, "events_sha256": file_hash(table_path)}
    temp_info = info_path.with_suffix(".json.tmp")
    temp_info.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_info.replace(info_path)
    return str(table_path), info


def validate_events(frame, round_numbers):
    if list(frame.columns) != EVENT_COLUMNS or frame.isna().any().any():
        raise ValueError("Неверная схема или пропуски в событиях")
    numeric = frame.select_dtypes(include="number")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Нечисловые/бесконечные поля")
    if not set(frame.event_type) <= set(EVENT_TYPES) - {"PAD", "UNK"}:
        raise ValueError("Неизвестный или запрещённый тип события")
    if not frame.actor_slot.between(0, 10).all() or not frame.target_slot.between(0, 10).all():
        raise ValueError("Некорректные локальные слоты")
    start = frame[frame.event_type.eq("START")]
    if len(start) != len(round_numbers) or sorted(start["round"].tolist()) != round_numbers or not start.elapsed.eq(0).all():
        raise ValueError("Не все раунды начинаются с START")
    if not frame.elapsed.ge(0).all() or not frame.groupby("round", sort=False).elapsed.diff().dropna().ge(0).all():
        raise ValueError("Порядок событий нарушен")
    side = np.where(frame.actor_slot.eq(0), 0, np.where(frame.actor_slot.le(5), 1, 2))
    if not np.array_equal(side, frame.side):
        raise ValueError("Сторона не согласована со слотом")


def distribution(lengths):
    return {"rounds": len(lengths), "mean": float(np.mean(lengths)),
            "p50": float(np.percentile(lengths, 50)), "p95": float(np.percentile(lengths, 95)),
            "max": int(np.max(lengths)), "over_256": int(np.sum(np.asarray(lengths) > 256))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, default=DATA / "position_states.parquet")
    parser.add_argument("--demos", type=Path, default=DATA / "position_demos.json")
    parser.add_argument("--output-dir", type=Path, default=DATA / "events")
    parser.add_argument("--base-events", type=Path,
                        help="Reuse the verified event rows of an earlier stage")
    parser.add_argument("--expected-demos", type=int, default=50)
    parser.add_argument("--demo-limit", type=int)
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    if args.demo_limit is not None and (args.demo_limit < 1 or args.output_dir.resolve() == (DATA / "events").resolve()):
        parser.error("Для --demo-limit нужен положительный предел и отдельный --output-dir")
    states = pd.read_parquet(args.states)
    dataset_hash = file_hash(args.states)
    items = json.loads(args.demos.read_text(encoding="utf-8"))
    if len(items) != args.expected_demos or {i["sha256"] for i in items} != set(states.demo_sha256):
        raise ValueError(f"Ожидался набор ровно {args.expected_demos} демок, совпадающий с состояниями")
    if args.states.resolve() != (DATA / "position_states.parquet").resolve() and args.output_dir.resolve() == (DATA / "events").resolve():
        parser.error("Custom states require a separate --output-dir")
    if args.demo_limit is not None:
        items = items[:args.demo_limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables, infos = [], []
    base_events = None
    reused = set()
    if args.base_events:
        base_info = json.loads((args.base_events / "event_manifest.json").read_text(encoding="utf-8"))
        base_path = args.base_events / "events.parquet"
        if base_info["schema_version"] != EVENT_SCHEMA_VERSION or file_hash(base_path) != base_info["events_sha256"]:
            raise ValueError("Unverified base event schema/hash")
        base_events = pd.read_parquet(base_path)
        reused = set(base_events.demo_sha256)
        if not reused <= {item["sha256"] for item in items}:
            raise ValueError("Base event demos absent from new stage")
        tables.append(base_events)
        infos.extend(base_info["files"])
    tasks = [(item, sorted(int(n) for n in states.loc[states.demo_sha256.eq(item["sha256"]), "round"].unique()), dataset_hash)
             for item in items if item["sha256"] not in reused]
    pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    try:
        results = pool.map(extract_one, tasks) if pool else map(extract_one, tasks)
        for index, (path, info) in enumerate(results, start=1):
            tables.append(pd.read_parquet(path))
            infos.append(info)
            print(f"Events extracted {index}/{len(tasks)} {info['file']}: {info['events']} событий / {info['rounds']} раундов; reused {len(reused)} demos", flush=True)
    finally:
        if pool:
            pool.shutdown()
    events = pd.concat(tables, ignore_index=True).sort_values(
        ["demo_sha256", "round", "tick"], kind="stable").reset_index(drop=True)
    if events.groupby("demo_sha256").split.nunique().max() != 1:
        raise ValueError("Одна демка в нескольких разделениях")
    counts = events.groupby(["split", "demo_sha256", "round"], sort=True).size()
    selected_states = states[states.demo_sha256.isin(events.demo_sha256)]
    if len(counts) != len(selected_states[["demo_sha256", "round"]].drop_duplicates()):
        raise ValueError("Набор раундов не сохранился")
    if base_events is not None:
        pd.testing.assert_frame_equal(events.loc[events.demo_sha256.isin(reused)].reset_index(drop=True), base_events, check_exact=True)
    expected_roles = states[["demo_sha256", "split", "cohort"]].drop_duplicates().set_index("demo_sha256")
    event_roles = events[["demo_sha256", "split", "cohort"]].drop_duplicates().set_index("demo_sha256")
    pd.testing.assert_frame_equal(event_roles.sort_index(), expected_roles.loc[event_roles.index].sort_index(), check_exact=True)
    temp = args.output_dir / "events.parquet.tmp"
    events.to_parquet(temp, index=False)
    temp.replace(args.output_dir / "events.parquet")
    manifest = {
        "schema_version": EVENT_SCHEMA_VERSION, "source_state_dataset_sha256": dataset_hash,
        "source_state_file": args.states.resolve().relative_to(ROOT).as_posix(),
        "events_sha256": file_hash(args.output_dir / "events.parquet"),
        "demos": len(infos), "rounds": len(counts), "events": len(events),
        "event_types": {str(k): int(v) for k, v in events.event_type.value_counts().items()},
        "lengths": {str(split): distribution(group.to_numpy()) for split, group in counts.groupby(level="split")},
        "diagnostics": dict(sum((Counter(info["diagnostics"]) for info in infos), Counter())),
        "columns": EVENT_COLUMNS, "vocabulary": EVENT_TYPES, "map_asset_version": MAP_ASSET_VERSION,
        "policy": {
            "time": "freeze_end_tick <= event_tick < round_end_tick; query uses event_tick <= prediction_tick",
            "identity": "10-player freeze-time roster; local CT1..5/T6..10 slots reset each round; no SteamIDs/names as features",
            "same_tick": "deterministic type priority then source order; not a recovered physical subtick order; query includes whole tick",
            "coordinates": "world to Mirage radar /1024, unrounded; missing=0 with position_known=0; no future backfill",
            "grenades": "native weapon_fire from demo.shots; no duplicate projectile/trajectory throw tokens",
            "excluded": "individual firearm shots, terminal outcome events, future endpoints/lifetimes, victim_traded, stats, winner, reason",
            "masking": "delta time is computed by tokenizer from the actually selected sequence; PAD not emitted as an event",
        },
        "files": infos,
    }
    (args.output_dir / "event_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ["demos", "rounds", "events", "event_types", "lengths", "diagnostics"]},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
