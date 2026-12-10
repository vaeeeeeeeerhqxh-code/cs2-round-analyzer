"""Проверить расширенный набор, не обучая и не изменяя действующие модели."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from position_features import BASE_FEATURES, POSITION_FEATURES

ROOT = Path(__file__).resolve().parent
KEY = ["demo_sha256", "tick"]
ROUND_KEY = ["demo_sha256", "round"]
ARCHIVABLE_32_FILES = frozenset({
    "position_model.joblib", "position_baseline_model.joblib", "position_model_metrics.json",
    "experiment_history.json", "dataset_progress.json",
})


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def counts(table):
    return {
        "demos": int(table.demo_sha256.nunique()),
        "rounds": int(len(table[ROUND_KEY].drop_duplicates())),
        "states": int(len(table)),
    }


def preserved_previous_files(expected_hashes, root=ROOT):
    """После переобучения только пять результатов могут проверяться по архиву."""
    actual_hashes, sources = {}, {}
    for name, expected in expected_hashes.items():
        source = root / name
        digest = sha256(source) if source.is_file() else None
        if digest != expected and name in ARCHIVABLE_32_FILES:
            source = root / "data" / "history" / "position_32" / name
            digest = sha256(source) if source.is_file() else None
        actual_hashes[name] = digest
        sources[name] = source.relative_to(root).as_posix()
    return actual_hashes, sources


def validate(folder, expected_demos=50, expected_train=41, expected_test=9, report_path=None):
    report_path = Path(report_path).resolve() if report_path is not None else folder / "validation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, condition):
        checks.append({"name": name, "passed": bool(condition)})
        if not condition:
            raise ValueError(name)

    def exact(name, left, right, keys):
        try:
            pd.testing.assert_frame_equal(
                left.sort_values(keys).reset_index(drop=True),
                right.sort_values(keys).reset_index(drop=True),
                check_exact=True,
            )
        except AssertionError as error:
            checks.append({"name": name, "passed": False})
            raise ValueError(name) from error
        checks.append({"name": name, "passed": True})

    report = {
        "status": "failed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "collection": folder.name,
        "validation_scope": "dataset integrity and archived pilot preservation",
        "trainer_invoked": False,
        "checks": checks,
    }
    try:
        previous_hashes = json.loads((folder / "previous_32_hashes.json").read_text(encoding="utf-8"))
        current_hashes, previous_sources = preserved_previous_files(previous_hashes)
        report["previous_32_sources"] = previous_sources
        check("previous_32_data_models_and_history_preserved", current_hashes == previous_hashes)

        states = pd.read_parquet(folder / "position_states.parquet")
        players = pd.read_parquet(folder / "player_positions.parquet")
        old_states = pd.read_parquet(ROOT / "data" / "position_states.parquet")
        old_players = pd.read_parquet(ROOT / "data" / "player_positions.parquet")
        original = pd.read_parquet(ROOT / "data" / "cs2-round-states.parquet")
        demos = json.loads((folder / "position_demos.json").read_text(encoding="utf-8"))
        manifest = json.loads((folder / "demo_sources.json").read_text(encoding="utf-8"))
        sources = manifest["demos"]
        features = BASE_FEATURES + POSITION_FEATURES
        check("state_schema_41_columns_same_order_and_types", list(states.columns) == list(old_states.columns)
              and len(states.columns) == 41 and states.dtypes.equals(old_states.dtypes))
        check("player_schema_17_columns_same_order_and_types", list(players.columns) == list(old_players.columns)
              and len(players.columns) == 17 and players.dtypes.equals(old_players.dtypes))
        check("34_numeric_features_finite", len(features) == 34
              and np.isfinite(states[features].to_numpy(dtype=float)).all())
        check("raw_coordinates_finite", np.isfinite(
            players[["x", "y", "world_x", "world_y", "world_z"]].to_numpy(dtype=float)).all())
        check("no_missing_identity_or_target_values", not states.isna().any().any()
              and not players.drop(columns="name").isna().any().any())
        check("unique_state_keys", not states.duplicated(KEY).any())
        check("unique_player_keys", not players.duplicated(KEY + ["steamid"]).any())
        check("exactly_50_unique_demos", states.demo_sha256.nunique() == expected_demos)
        check("split_values_and_whole_demo_partition", set(states.split) == {"train", "test"}
              and states.groupby("demo_sha256").split.nunique().eq(1).all())
        check("41_train_and_9_test_demos", states.loc[states.split.eq("train"), "demo_sha256"].nunique() == expected_train
              and states.loc[states.split.eq("test"), "demo_sha256"].nunique() == expected_test)
        check("one_filename_per_hash_and_one_hash_per_filename", states.groupby("demo_sha256").demo_filename.nunique().eq(1).all()
              and states.groupby("demo_filename").demo_sha256.nunique().eq(1).all())
        check("binary_target_constant_per_round", states.ct_win.isin([0, 1]).all()
              and states.groupby(ROUND_KEY).ct_win.nunique().eq(1).all())
        check("binary_bomb_planted", states.bomb_planted.isin([0, 1]).all())
        check("player_health_in_0_100", players.hp.between(0, 100).all())
        check("equipment_nonnegative", players.equipment_value.ge(0).all())
        check("steamids_present_as_numeric_strings", players.steamid.str.fullmatch(r"\d+").all())
        check("only_CT_T_sides", set(players.side) == {"CT", "T"})

        size = players.groupby(KEY).agg(rows=("steamid", "size"), unique_players=("steamid", "nunique"))
        check("10_unique_players_per_state", size.rows.eq(10).all() and size.unique_players.eq(10).all()
              and len(size) == len(states) and len(players) == 10 * len(states))
        sides = players.groupby(KEY + ["side"]).size().unstack("side", fill_value=0)
        check("5_CT_and_5_T_per_state", sides[["CT", "T"]].eq(5).all().all())
        joined = players.merge(states[KEY + ["demo_filename", "split", "round", "cohort"]], on=KEY,
                               how="outer", suffixes=("_player", "_state"), indicator=True, validate="many_to_one")
        check("complete_raw_state_join", joined._merge.eq("both").all())
        check("raw_state_metadata_agrees", all(
            joined[f"{col}_player"].eq(joined[f"{col}_state"]).all()
            for col in ["demo_filename", "split", "round", "cohort"]))
        check("constant_10_player_roster_per_round", players.groupby(ROUND_KEY).steamid.nunique().eq(10).all())

        ordered = states.sort_values(ROUND_KEY + ["tick"])
        check("every_round_starts_at_zero_seconds", ordered.groupby(ROUND_KEY).elapsed.first().eq(0).all())
        delta = ordered.groupby(ROUND_KEY).elapsed.diff().dropna()
        check("positive_sampling_in_whole_five_second_steps", states.elapsed.ge(0).all() and delta.gt(0).all()
              and np.allclose(delta / 5.0, np.round(delta / 5.0), atol=1e-9, rtol=0))
        check("bomb_cannot_become_unplanted_during_round", ordered.groupby(ROUND_KEY).bomb_planted.diff().dropna().ge(0).all())
        first = players.loc[players.tick.eq(players.groupby(ROUND_KEY).tick.transform("min"))]
        check("all_10_players_alive_at_round_start", first.hp.gt(0).all())

        old_hashes = set(old_states.demo_sha256)
        new_hashes = set(states.demo_sha256) - old_hashes
        check("exactly_18_new_demo_hashes", len(old_hashes) == 32 and old_hashes <= set(states.demo_sha256)
              and len(new_hashes) == expected_demos - 32)
        check("new_demos_not_in_original_271", new_hashes.isdisjoint(set(original.demo_sha256)))
        new = states.loc[states.demo_sha256.isin(new_hashes)]
        check("all_new_demos_train_only", new.split.eq("train").all())
        check("new_cohort_expansion_50_train", new.cohort.eq("expansion_50_train").all())
        source_by_hash = {item["expected_sha256"]: item for item in sources}
        check("source_hashes_and_names_unique", len(source_by_hash) == len(sources)
              and len({item["filename"] for item in sources}) == len(sources))
        check("new_hashes_have_pinned_provenance", new_hashes <= set(source_by_hash)
              and all(manifest["revision"] in source_by_hash[digest]["url"] for digest in new_hashes))
        check("new_original_filenames_not_in_271", {
            source_by_hash[digest]["original_filename"] for digest in new_hashes
        }.isdisjoint(set(original.demo_filename)))
        check("new_match_ids_unique_and_not_in_previous_24_sources", len({source_by_hash[d]["match_id"] for d in new_hashes}) == len(new_hashes)
              and {source_by_hash[d]["match_id"] for d in new_hashes}.isdisjoint({
                  item["match_id"] for item in json.loads((ROOT / "data" / "demo_sources.json").read_text(encoding="utf-8"))["demos"]}))
        exact("old_32_states_exactly_preserved", states.loc[states.demo_sha256.isin(old_hashes)], old_states, KEY)
        exact("old_32_player_rows_exactly_preserved", players.loc[players.demo_sha256.isin(old_hashes)], old_players, KEY + ["steamid"])
        exact("previous_9_test_demos_exactly_unchanged", states.loc[states.split.eq("test")],
              old_states.loc[old_states.split.eq("test")], KEY)

        check("demo_metadata_matches_tables", len(demos) == expected_demos
              and {d["sha256"] for d in demos} == set(states.demo_sha256)
              and all(d["states"] == len(states.loc[states.demo_sha256.eq(d["sha256"])])
                      and d["rounds"] == states.loc[states.demo_sha256.eq(d["sha256"]), "round"].nunique()
                      and states.loc[states.demo_sha256.eq(d["sha256"]), "split"].eq(d["split"]).all()
                      and d["interval_seconds"] == 5 for d in demos))
        # Отсутствующий ответ парсера нельзя подменять выдуманной позицией.
        # Список всех запросов позволяет учитывать и пропуски на границе раунда.
        sampling = []
        internal_missing = {}
        for digest, group in ordered.groupby("demo_sha256"):
            found = set()
            valid_strides = True
            for _, rnd in group.groupby("round"):
                previous = None
                for row in rnd.itertuples():
                    if previous is not None:
                        steps = int(round((row.elapsed - previous.elapsed) / 5.0))
                        stride = (row.tick - previous.tick) / steps
                        valid_strides = valid_strides and stride > 0 and float(stride).is_integer()
                        found.update(int(previous.tick + k * stride) for k in range(1, steps))
                    previous = row
            check(f"integer_positive_tick_strides_{digest}", valid_strides)
            internal_missing[digest] = found
        for demo in demos:
            digest = demo["sha256"]
            tick_lists = {name: demo[name] for name in [
                "requested_snapshot_ticks", "missing_snapshot_ticks", "invalid_snapshot_ticks"]}
            check(f"sampling_diagnostics_have_unique_integer_ticks_{digest}", all(
                all(isinstance(tick, int) and tick >= 0 for tick in values) and len(values) == len(set(values))
                for values in tick_lists.values()))
            requested, missing, invalid = (set(tick_lists[name]) for name in [
                "requested_snapshot_ticks", "missing_snapshot_ticks", "invalid_snapshot_ticks"])
            actual = set(states.loc[states.demo_sha256.eq(digest), "tick"])
            check(f"requested_ticks_exactly_partitioned_{digest}", requested == actual | missing | invalid
                  and actual.isdisjoint(missing) and actual.isdisjoint(invalid) and missing.isdisjoint(invalid))
            check(f"skipped_frames_exactly_documented_{digest}", demo["skipped_frames"] == len(missing) + len(invalid))
            check(f"no_invalid_player_frames_{digest}", not invalid)
            check(f"every_internal_gap_documented_{digest}", internal_missing[digest] <= missing | invalid)
            check(f"missing_snapshots_only_in_new_train_demos_{digest}", not missing or (
                digest in new_hashes and demo["split"] == "train" and demo["cohort"] == "expansion_50_train"))
            if digest in old_hashes:
                check(f"no_new_gaps_or_skips_in_old_32_{digest}", not missing and not invalid
                      and not internal_missing[digest] and demo["skipped_frames"] == 0)
            sampling.append({"demo_sha256": digest, "filename": demo["file"],
                             "requested": len(requested), "complete": len(actual),
                             "missing": len(missing), "invalid": len(invalid),
                             "internal_missing": len(internal_missing[digest])})

        # Независимо пересчитываем простые агрегаты из строк отдельных игроков.
        live = players.loc[players.hp.gt(0)]
        live_agg = live.groupby(KEY + ["side"]).agg(
            alive=("steamid", "size"), hp=("hp", "sum"), equipment=("equipment_value", "sum"),
            kits=("defuse_kit", "sum"), mean_x=("x", "mean"), mean_y=("y", "mean"))
        indexed = states.set_index(KEY)
        for side, prefix in [("CT", "ct"), ("T", "t")]:
            expected = live_agg.xs(side, level="side").reindex(indexed.index)
            for col in ["alive", "hp", "equipment"]:
                check(f"raw_recomputed_{prefix}_{col}", np.allclose(indexed[f"{prefix}_{col}"], expected[col].fillna(0), rtol=0, atol=1e-9))
            if side == "CT":
                check("raw_recomputed_ct_defuse_kits", np.allclose(indexed.ct_defuse_kits, expected.kits.fillna(0), rtol=0, atol=1e-9))
            for axis in ["x", "y"]:
                check(f"raw_recomputed_{prefix}_mean_{axis}", np.allclose(
                    indexed[f"{prefix}_mean_{axis}"], expected[f"mean_{axis}"].fillna(512) / 1024, rtol=0, atol=1e-12))
            check(f"zone_counts_sum_to_{prefix}_alive", indexed[[f"{prefix}_zone_{i}" for i in range(9)]].sum(axis=1).eq(indexed[f"{prefix}_alive"]).all())

        report.update({
            "status": "passed", "total": counts(states),
            "player_rows": int(len(players)), "new": counts(new),
            "by_split": {str(label): counts(table) for label, table in states.groupby("split")},
            "by_cohort": {str(label): counts(table) for label, table in states.groupby("cohort")},
            "side_rows": {str(label): int(value) for label, value in players.side.value_counts().items()},
            "round_outcomes": {str(int(label)): int(value) for label, value in states.drop_duplicates(ROUND_KEY).ct_win.value_counts().sort_index().items()},
            "files_sha256": {name: sha256(folder / name) for name in [
                "position_states.parquet", "player_positions.parquet", "position_demos.json", "demo_sources.json"]},
            "new_demo_sha256": sorted(new_hashes),
            "previous_32_hashes": current_hashes,
            "sampling": {
                "requested_snapshots": sum(item["requested"] for item in sampling),
                "complete_snapshots": len(states),
                "missing_snapshots": sum(item["missing"] for item in sampling),
                "invalid_snapshots": sum(item["invalid"] for item in sampling),
                "by_demo": sampling,
            },
        })
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "data" / "position_dataset_50")
    parser.add_argument("--report", type=Path,
                        help="Отдельный отчёт; без параметра используется <folder>/validation.json")
    args = parser.parse_args()
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    report_path = args.report.resolve() if args.report else folder / "validation.json"
    report = validate(folder, report_path=report_path)
    print(json.dumps({key: report[key] for key in ["status", "total", "new", "by_split", "player_rows"]}, ensure_ascii=False, indent=2))
    print(f"Проверок пройдено: {len(report['checks'])}. Отчёт: {report_path}")


if __name__ == "__main__":
    main()
