"""Извлечь признаки и позиции из Mirage .dem, с кешем по SHA-256."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
import polars as pl
from awpy import Demo, data

from position_features import frame_features

from project_paths import ROOT
SCHEMA = 4


def extract(path, digest, split, seconds, meta):
    demo = Demo(path)
    if demo.header["map_name"] != "de_mirage":
        raise ValueError(f"Ожидалась Mirage: {path.name}")
    rounds = demo.rounds.filter(
        pl.col("freeze_end_tick").is_not_null(),
        pl.col("end_tick") > pl.col("freeze_end_tick"),
        pl.col("winner_side").is_in(["counter-terrorist", "terrorist"]),
        ~pl.col("is_knife_round"),
    )
    bomb = demo.bomb.filter(pl.col("event") == "finish_plant")
    tick_round = {}
    stride = max(1, round(seconds * demo.tick_rate))
    for rnd in rounds.iter_rows(named=True):
        start, end = int(rnd["freeze_end_tick"]), int(rnd["end_tick"])
        plants = bomb.filter(pl.col("tick").is_between(start, end))["tick"].to_list()
        for tick in range(start, end, stride):
            tick_round[tick] = (rnd, start, min(plants) if plants else None)
    snapshots = demo.snapshots(ticks=sorted(tick_round))
    # У тренера иногда та же side, что у игроков, но health=0. Состав
    # определяем один раз в начале раунда, затем сохраняем и погибших игроков.
    start_ticks = {start for _, start, _ in tick_round.values()}
    rosters = {}
    for (tick,), group in snapshots.filter(pl.col("tick").is_in(start_ticks)).group_by("tick"):
        active = group.filter(pl.col("health") > 0,
                              pl.col("side").is_in(["counter-terrorist", "terrorist"]))
        if (len(active) == 10 and active["steamid"].n_unique() == 10
                and len(active.filter(pl.col("side") == "counter-terrorist")) == 5):
            rosters[tick] = set(active["steamid"].to_list())
    rows, positions = [], []
    missing_ticks = sorted(set(tick_round) - set(snapshots["tick"].to_list()))
    invalid_ticks = []
    for (tick,), group in snapshots.group_by("tick", maintain_order=True):
        rnd, start, plant = tick_round[tick]
        roster = rosters.get(start, set())
        players, raw = [], []
        key = {"demo_filename": path.name, "demo_sha256": digest, "split": split,
               "round": int(rnd["round_num"]), "tick": int(tick)}
        for p in group.iter_rows(named=True):
            if p["steamid"] not in roster:
                continue
            if p["side"] not in ("counter-terrorist", "terrorist"):
                continue
            if p["steamid"] is None or p["health"] is None or any(
                    p[field] is None or not math.isfinite(p[field]) for field in ("x", "y", "z")):
                continue
            player = {
                "side": "CT" if p["side"] == "counter-terrorist" else "T",
                "x": (p["x"] - meta["pos_x"]) / meta["scale"],
                "y": (meta["pos_y"] - p["y"]) / meta["scale"],
                "hp": p["health"], "equipment_value": p["equipment_value"] or 0,
                "defuse_kit": bool(p["has_defuser"]),
            }
            players.append(player)
            raw.append({**key, "steamid": str(p["steamid"]), "name": p["name"],
                        **player, "world_x": p["x"], "world_y": p["y"], "world_z": p["z"]})
        # Отсутствующего игрока нельзя считать погибшим.
        if (len(players) != 10 or len({p["steamid"] for p in raw}) != 10
                or sum(p["side"] == "CT" for p in players) != 5):
            invalid_ticks.append(int(tick))
            continue
        rows.append({**key, "ct_win": int(rnd["winner_side"] == "counter-terrorist"),
                     **frame_features(players, (tick - start) / demo.tick_rate,
                                      plant is not None and tick >= plant)})
        positions.extend(raw)
    if not rows:
        raise ValueError(f"Нет полных кадров: {path.name}")
    diagnostics = {
        "skipped": len(missing_ticks) + len(invalid_ticks),
        "tick_rate": float(demo.tick_rate),
        "requested_snapshot_ticks": sorted(tick_round),
        "missing_snapshot_ticks": missing_ticks,
        "invalid_snapshot_ticks": sorted(invalid_ticks),
    }
    return pd.DataFrame(rows), pd.DataFrame(positions), diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--sources", type=Path, default=ROOT / "data" / "demo_sources.json")
    parser.add_argument("--cache-dir", type=Path,
                        help="Общий кеш позволяет повторно использовать уже обработанные демки")
    parser.add_argument("--expected-demos", type=int,
                        help="Не сохранять итоговые таблицы, если число демок отличается")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds должен быть положительным")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache = args.cache_dir.resolve() if args.cache_dir else out / "position_cache"
    cache.mkdir(parents=True, exist_ok=True)
    reference = pd.read_parquet(ROOT / "data" / "cs2-round-states.parquet")
    reference = reference[["demo_filename", "demo_sha256", "split"]].drop_duplicates()
    sources_path = args.sources
    sources = json.loads(sources_path.read_text(encoding="utf-8")) if sources_path.exists() else {}
    source_items = sources.get("demos", []) if isinstance(sources, dict) else sources
    sources_by_name = {item["filename"]: item for item in source_items}
    meta = data.map_data(2000950)["de_mirage"]
    states, players, files = [], [], []
    for path in sorted((ROOT / "demos").glob("*.dem")):
        candidates = reference[reference.demo_filename == path.name]
        source = sources_by_name.get(path.name)
        if candidates.empty and source is None:
            print(f"Пропуск {path.name}: нет разделения в исходном наборе", flush=True)
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        matching = candidates[candidates.demo_sha256 == digest]
        if source is not None:
            if source.get("expected_sha256") and source["expected_sha256"] != digest:
                raise ValueError(f"SHA-256 источника не совпал: {path.name}")
            split = source["split"]
        elif len(matching):
            split = matching.iloc[0].split
        elif candidates.split.nunique() == 1:
            split = candidates.iloc[0].split
        else:
            raise ValueError(f"Неоднозначное разделение {path.name}")
        if split not in ("train", "test"):
            raise ValueError(f"Неизвестное разделение: {split}")
        prefix = cache / f"{digest}_v{SCHEMA}_{args.seconds:g}"
        state_path, player_path = Path(f"{prefix}_states.parquet"), Path(f"{prefix}_players.parquet")
        meta_path = Path(f"{prefix}.json")
        if state_path.exists() and player_path.exists() and meta_path.exists():
            df, raw = pd.read_parquet(state_path), pd.read_parquet(player_path)
            diagnostics = json.loads(meta_path.read_text())
        else:
            df, raw, diagnostics = extract(path, digest, split, args.seconds, meta)
            df.to_parquet(state_path, index=False)
            raw.to_parquet(player_path, index=False)
            meta_path.write_text(json.dumps(diagnostics), encoding="utf-8")
        for table in (df, raw):
            table["split"] = split
            table["demo_filename"] = path.name
            table["cohort"] = source.get("cohort", "expansion") if source else "legacy_pilot"
        states.append(df)
        players.append(raw)
        files.append({"file": path.name, "split": split, "sha256": digest,
                      "matches_reference": bool(len(matching)), "states": len(df),
                      "rounds": int(df["round"].nunique()), "skipped_frames": diagnostics["skipped"],
                      "tick_rate": diagnostics["tick_rate"],
                      "requested_snapshot_ticks": diagnostics["requested_snapshot_ticks"],
                      "missing_snapshot_ticks": diagnostics["missing_snapshot_ticks"],
                      "invalid_snapshot_ticks": diagnostics["invalid_snapshot_ticks"],
                      "interval_seconds": args.seconds,
                      "cohort": source.get("cohort", "expansion") if source else "legacy_pilot",
                      "source_url": source["url"] if source else None})
        print(f"{path.name}: {len(df)} состояний, {df['round'].nunique()} раундов ({split})", flush=True)
    if not states:
        raise SystemExit("Положите выбранные .dem в demos/")
    if args.expected_demos is not None and len(files) != args.expected_demos:
        raise ValueError(f"Ожидалось {args.expected_demos} демок, обработано {len(files)}")
    df, raw = pd.concat(states, ignore_index=True), pd.concat(players, ignore_index=True)
    if df.duplicated(["demo_sha256", "tick"]).any():
        raise ValueError("Повторяющиеся состояния")
    assert df.groupby("demo_sha256").split.nunique().max() == 1
    assert df.groupby(["demo_sha256", "round"]).ct_win.nunique().max() == 1
    assert len(raw) == 10 * len(df)
    df.to_parquet(out / "position_states.parquet", index=False)
    raw.to_parquet(out / "player_positions.parquet", index=False)
    (out / "position_demos.json").write_text(json.dumps(files, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Готово: {len(df)} состояний, {len(raw)} позиций, {len(files)} демок", flush=True)


if __name__ == "__main__":
    main()
