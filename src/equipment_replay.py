"""Exact-tick equipment for enriched models, separate from the old replay path."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from event_replay import EventReplayUnavailable, _apply_probabilities, source_metadata
from position_features import frame_features
from project_paths import project_file

EQUIPMENT_BASE = "equipment_base"
EQUIPMENT_POSITION = "equipment_position"
EQUIPMENT_GRU = "equipment_gru"
EQUIPMENT_MLP = "equipment_mlp"
EQUIPMENT_BASE_70 = "equipment_base_70"
EQUIPMENT_POSITION_70 = "equipment_position_70"
EQUIPMENT_GRU_70 = "equipment_gru_70"
EQUIPMENT_MLP_70 = "equipment_mlp_70"
TACTICAL_POSITION_70 = "tactical_position_70"
TACTICAL_GRU_70 = "tactical_gru_70"
TACTICAL_MLP_70 = "tactical_mlp_70"
TUNED_POSITION_70 = "tuned_position_70"
TUNED_GRU_70 = "tuned_gru_70"
TUNED_MLP_70 = "tuned_mlp_70"
TUNED_KEYS = {TUNED_POSITION_70, TUNED_GRU_70, TUNED_MLP_70}
HGB_POSITION_70 = "hgb_position_70"
HGB_REGULARIZED_70 = "hgb_regularized_70"
HGB_KEYS = {HGB_POSITION_70, HGB_REGULARIZED_70}
TACTICAL_KEYS = {TACTICAL_POSITION_70, TACTICAL_GRU_70, TACTICAL_MLP_70, *TUNED_KEYS, *HGB_KEYS}
EQUIPMENT_KEYS = {EQUIPMENT_BASE, EQUIPMENT_POSITION, EQUIPMENT_GRU, EQUIPMENT_MLP,
                  EQUIPMENT_BASE_70, EQUIPMENT_POSITION_70, EQUIPMENT_GRU_70, EQUIPMENT_MLP_70,
                  *TACTICAL_KEYS}
SIDECAR_SCHEMA = 1


def equipment_stage(key):
    return 70 if key in {EQUIPMENT_BASE_70, EQUIPMENT_POSITION_70, EQUIPMENT_GRU_70, EQUIPMENT_MLP_70, *TACTICAL_KEYS} else 50


def equipment_kind(key):
    if key in TACTICAL_KEYS:
        return {TACTICAL_POSITION_70: EQUIPMENT_POSITION, TACTICAL_GRU_70: EQUIPMENT_GRU,
                TACTICAL_MLP_70: EQUIPMENT_MLP, TUNED_POSITION_70: EQUIPMENT_POSITION,
                TUNED_GRU_70: EQUIPMENT_GRU, TUNED_MLP_70: EQUIPMENT_MLP,
                HGB_POSITION_70: EQUIPMENT_POSITION, HGB_REGULARIZED_70: EQUIPMENT_POSITION}[key]
    return key.removesuffix("_70")


def equipment_dataset_folder(root, stage=50):
    return Path(root) / "data" / f"position_dataset_{int(stage)}"


def equipment_folder(root, stage=50):
    return equipment_dataset_folder(root, stage) / "equipment"


def equipment_model_path(root, key):
    base = (equipment_dataset_folder(root, 70) / "tactical" if key in TACTICAL_KEYS else
            equipment_folder(root, equipment_stage(key)))
    if key in TUNED_KEYS:
        base = base / "tuning"
    if key in HGB_KEYS:
        directory = "hgb_regularized" if key == HGB_REGULARIZED_70 else "hgb"
        return base / directory / "position_model.joblib"
    kind = equipment_kind(key)
    return base / ("event_gru/model.keras" if kind == EQUIPMENT_GRU else
                   "mlp/model.keras" if kind == EQUIPMENT_MLP else
                   "classic/position_baseline_model.joblib" if kind == EQUIPMENT_BASE else
                   "classic/position_model.joblib")


def _artifact_names(root, key):
    if equipment_kind(key) == EQUIPMENT_GRU:
        return ("model.keras", "tokenizer.json", "state_scaler.npz", "metrics.json")
    if equipment_kind(key) == EQUIPMENT_MLP:
        return ("model.keras", "feature_schema.json", "state_scaler.npz", "metrics.json")
    return (equipment_model_path(root, key).name, "position_model_metrics.json")


def equipment_model_ready(root, key):
    directory = equipment_model_path(root, key).parent
    names = _artifact_names(root, key)
    dataset = equipment_dataset_folder(root, equipment_stage(key))
    shared = [dataset / "events" / name for name in ("events.parquet", "event_manifest.json")]
    shared.append(dataset / "position_demos.json")
    if key in TACTICAL_KEYS:
        shared.append(project_file(root, "mirage_zones.json"))
    return all((directory / name).is_file() for name in names) and all(path.is_file() for path in shared)


def equipment_revision(root, key):
    directory = equipment_model_path(root, key).parent
    paths = [directory / name for name in _artifact_names(root, key)]
    paths += [equipment_dataset_folder(root, equipment_stage(key)) / "events" / name
              for name in ("events.parquet", "event_manifest.json")]
    if key in TACTICAL_KEYS:
        paths.append(project_file(root, "mirage_zones.json"))
    revision = tuple(path.stat().st_mtime_ns for path in paths)
    return revision + (_sha(project_file(root, "mirage_zones.json")),) if key in TACTICAL_KEYS else revision


def _sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def equipment_source_metadata(root, source_demo, source_sha256=None, stage=50):
    if int(stage) == 50:
        return source_metadata(root, source_demo, source_sha256)
    if not source_demo:
        raise EventReplayUnavailable("У этого повтора не указан исходный файл демки.")
    dataset = equipment_dataset_folder(root, stage)
    items = json.loads((dataset / "position_demos.json").read_text(encoding="utf-8"))
    name = Path(source_demo).name
    matches = [item for item in items if item["file"] == name]
    if not matches:
        matches = [item for item in items if item["file"].split("__", 1)[-1] == name]
    if source_sha256:
        matches = [item for item in matches if item["sha256"] == source_sha256]
    if len(matches) != 1:
        raise EventReplayUnavailable(f"Для этой демки нет однозначного журнала в этапе {stage}.")
    selected = matches[0]
    if selected.get("split") == "holdout":
        raise EventReplayUnavailable("Свежие holdout-матчи зарезервированы для отдельной итоговой проверки.")
    manifest = json.loads((dataset / "events/event_manifest.json").read_text(encoding="utf-8"))
    event_meta = [item for item in manifest.get("files", [])
                  if item.get("sha256", item.get("demo_sha256")) == selected["sha256"]]
    if len(event_meta) != 1:
        raise EventReplayUnavailable("Метаданные полного журнала этой демки не найдены.")
    return {**selected, **event_meta[0], "sha256": selected["sha256"], "file": selected["file"]}


def reserved_holdout_source(root, source_demo, source_sha256=None):
    path = equipment_dataset_folder(root, 70) / "position_demos.json"
    if not path.is_file() or not source_demo:
        return False
    items = json.loads(path.read_text(encoding="utf-8"))
    name = Path(source_demo).name
    return any(item.get("split") == "holdout" and
               (item.get("sha256") == source_sha256 if source_sha256 else
                item["file"] == name or item["file"].split("__", 1)[-1] == name)
               for item in items)


def replay_requests(root, index, replays, stage=50, metadata=None):
    """Recover exact ticks; no asof/nearest equipment lookup is permitted."""
    meta = metadata or equipment_source_metadata(root, index.get("source_demo"), index.get("source_sha256"), stage)
    rate = float(meta["tick_rate"])
    if not np.isfinite(rate) or rate <= 0:
        raise EventReplayUnavailable("Некорректный tick rate записи.")
    boundaries = {int(item["round"]): item for item in meta["round_boundaries"]}
    rows = []
    for number, replay in replays.items():
        number = int(number)
        if number not in boundaries:
            raise EventReplayUnavailable("Для раунда не найдены точные границы.")
        boundary = boundaries[number]
        start, end = int(boundary["start_tick"]), int(boundary["end_tick"])
        outcome = float(replay.get("outcome_time", replay["duration"]))
        if abs(outcome - (end - start) / rate) > .011:
            raise EventReplayUnavailable("Повтор и экипировка относятся к разным границам раунда.")
        for frame in replay["frames"]:
            if frame["time"] >= outcome:
                continue
            if rate >= 100 and "tick" not in frame:
                raise EventReplayUnavailable("Нужно заново извлечь повтор с точными ticks.")
            tick = int(frame["tick"]) if "tick" in frame else start + round(float(frame["time"]) * rate)
            if not start <= tick < end or abs((tick - start) / rate - frame["time"]) > .0051:
                raise EventReplayUnavailable("Не удалось точно восстановить tick кадра.")
            rows.append({"round": number, "tick": int(tick), "elapsed": (tick - start) / rate})
    requests = pd.DataFrame(rows)
    if requests.empty or requests.duplicated(["round", "tick"]).any():
        raise EventReplayUnavailable("Пустые или повторяющиеся кадры повтора.")
    return meta, requests


def equipment_sidecar(root, index, replays, replay_dir=None, stage=50):
    """Load portable sample or cache; extract native snapshots at exact ticks."""
    from equipment_features import SCHEMA_VERSION

    root = Path(root)
    if index.get("import_schema_version") is not None:
        from demo_import import local_import_metadata
        try:
            meta = local_import_metadata(replay_dir, index)
        except (ValueError, TypeError, OSError) as error:
            raise EventReplayUnavailable(str(error)) from error
        meta, requests = replay_requests(root, index, replays, stage, metadata=meta)
        signature = hashlib.sha256(requests[["round", "tick"]].to_numpy(dtype="int64").tobytes()).hexdigest()
        table = pd.read_parquet(Path(replay_dir) / "equipment.parquet")
        counts = table.groupby("tick").steamid.agg(["size", "nunique"])
        if (meta.get("equipment_schema_version") != SCHEMA_VERSION or meta.get("requests_sha256") != signature
                or len(table) != len(requests) * 10 or len(counts) != len(requests)
                or not counts.eq(10).all().all() or set(counts.index) != set(requests.tick)):
            raise EventReplayUnavailable("Точные кадры импортированной демки не совпали со снаряжением")
        return meta, requests, table
    meta, requests = replay_requests(root, index, replays, stage)
    signature = hashlib.sha256(requests[["round", "tick"]].to_numpy(dtype="int64").tobytes()).hexdigest()
    portable = replay_dir is not None and Path(replay_dir).resolve() == (root / "data/sample_replay").resolve()
    directory = root / "data/sample_replay" if portable else root / "data/equipment_replay_cache" / f"v{SCHEMA_VERSION}_{meta['sha256']}_{signature[:16]}"
    table_path, manifest_path = directory / "equipment.parquet", directory / "equipment_manifest.json"
    expected = {"schema_version": SIDECAR_SCHEMA, "equipment_schema_version": SCHEMA_VERSION,
                "source_sha256": meta["sha256"], "requests_sha256": signature}
    if table_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (all(manifest.get(key) == value for key, value in expected.items())
                and manifest.get("equipment_sha256") == _sha(table_path)):
            table = pd.read_parquet(table_path)
            if len(table) == len(requests) * 10:
                return meta, requests, table
        if portable and int(stage) != 50:
            raise EventReplayUnavailable("Точные кадры нового этапа не совпали с сохранённым примером; исходный sidecar оставлен без изменений.")
        # A schema update is rebuilt from the original demo; the old file is
        # kept until a complete newly verified sidecar can replace it.
    source = root / "demos" / meta["file"]
    if Path(meta["file"]).name != meta["file"] or not source.is_file():
        raise EventReplayUnavailable("Для этого повтора нет точного журнала экипировки. Положите исходную .dem в demos/ и повторите выбор.")
    if _sha(source) != meta["sha256"]:
        raise EventReplayUnavailable("SHA-256 исходной демки не совпал.")
    from awpy import Demo
    from build_equipment_dataset import extract_player_equipment

    reference = pd.read_parquet(equipment_dataset_folder(root, stage) / "player_positions.parquet",
                                filters=[("demo_sha256", "==", meta["sha256"])])
    roster_by_round = {int(number): set(group.steamid.astype(str)) for number, group in reference.groupby("round")}
    rosters = {int(row.tick): roster_by_round[int(row.round)] for row in requests.itertuples()}
    try:
        table = extract_player_equipment(Demo(source), requests.tick.tolist(), rosters=rosters)
    except ValueError as error:
        raise EventReplayUnavailable(f"Не удалось извлечь точную экипировку: {error}") from error
    if not isinstance(table, pd.DataFrame):
        table = table.to_pandas()
    table["steamid"] = table.steamid.astype(str)
    counts = table.groupby("tick").steamid.agg(["size", "nunique"])
    if (len(counts) != len(requests) or not counts.eq(10).all().all()
            or set(counts.index) != set(requests.tick)):
        raise EventReplayUnavailable("Для одного из точных кадров нет полного состава десяти игроков.")
    table = table.drop(columns="round", errors="ignore").merge(requests[["round", "tick"]], on="tick", validate="many_to_one")
    directory.mkdir(parents=True, exist_ok=True)
    temporary = table_path.with_suffix(".parquet.tmp")
    table.to_parquet(temporary, index=False)
    temporary.replace(table_path)
    manifest = {**expected, "source_demo": meta["file"], "tick_rate": meta["tick_rate"],
                "frames": len(requests), "player_rows": len(table), "equipment_sha256": _sha(table_path),
                "policy": "native snapshots on the exact replay ticks; no forward/nearest filling"}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta, requests, table


def equipment_display(players):
    """UI-only summaries from the same exact snapshots used by the model."""
    from equipment_features import PLAYER_COUNT_FIELDS

    teams = {}
    for side in ("CT", "T"):
        live = [p for p in players if p["side"] == side and p["hp"] > 0]
        teams[side] = {
            "value": sum(int(p["equipment_value"]) for p in live),
            "alive": len(live),
            "armored": sum(int(p["armor"]) > 0 for p in live),
            "armor": sum(int(p["armor"]) for p in live),
            "helmets": sum(bool(p["helmet"]) for p in live),
            "kits": sum(bool(p["defuse_kit"]) for p in live),
            "inventory_complete": all(bool(p["inventory_known"]) for p in live),
            **{name: sum(int(p[name]) for p in live) for name in PLAYER_COUNT_FIELDS},
        }
    loadouts = {str(p["id"]): {
        "primary_weapon": str(p["primary_weapon"] or ""),
        "secondary_weapon": str(p["secondary_weapon"] or ""),
        "armor": int(p["armor"]), "helmet": bool(p["helmet"]),
        "inventory_known": bool(p["inventory_known"]),
        **{name: int(p[name]) for name in PLAYER_COUNT_FIELDS},
    } for p in players}
    return teams, loadouts


def predict_equipment_match(root, index, replays, key, replay_dir=None, predictor=None,
                            probability_mapper=None, metrics_override=None, *,
                            state_predictor=None, tactical_report_override=None, dataset_stage=None):
    from equipment_features import PLAYER_EQUIPMENT_FIELDS, equipment_frame_features

    root = Path(root)
    stage, kind = equipment_stage(key), equipment_kind(key)
    if dataset_stage is not None:
        stage = int(dataset_stage)
    if state_predictor is not None and metrics_override is None:
        raise EventReplayUnavailable("Для внешней сохранённой модели нужны её проверенные метрики.")
    dataset = equipment_dataset_folder(root, stage)
    meta, requests, equipment = equipment_sidecar(root, index, replays, replay_dir, stage)
    event_path = (Path(replay_dir) / "events.parquet" if index.get("import_schema_version") is not None
                  else dataset / "events/events.parquet")
    events = pd.read_parquet(event_path,
                             filters=[("demo_sha256", "==", meta["sha256"])])
    tactical_zones = None
    if key in TACTICAL_KEYS:
        from tactical_features import load_zones, tactical_frame_analysis
        directory = equipment_model_path(root, key).parent
        report_file = directory / ("position_model_metrics.json" if kind == EQUIPMENT_POSITION else "metrics.json")
        tactical_report = (dict(tactical_report_override) if tactical_report_override is not None else
                           json.loads(report_file.read_text(encoding="utf-8")))
        if tactical_report.get("zones_sha256") != _sha(project_file(root, "mirage_zones.json")):
            raise EventReplayUnavailable("Разметка зон не совпала с зафиксированной тактической моделью.")
        try:
            tactical_zones = load_zones(project_file(root, "mirage_zones.json"))
        except ValueError as error:
            raise EventReplayUnavailable(f"Не удалось прочитать разметку зон: {error}") from error
    by_tick = {int(tick): frame for tick, frame in equipment.groupby("tick")}
    request_by_round = {int(number): frame for number, frame in requests.groupby("round", sort=False)}
    rows, lengths = [], []
    for number, replay in replays.items():
        active = [frame for frame in replay["frames"] if frame["time"] < replay.get("outcome_time", replay["duration"])]
        round_requests = request_by_round[int(number)]
        round_events = events.loc[events["round"].eq(int(number))]
        plants = round_events.loc[round_events.event_type.eq("BOMB_PLANT"), "tick"].to_numpy()
        for frame, request in zip(active, round_requests.itertuples()):
            native = by_tick[int(request.tick)]
            native_by_id = {str(p["steamid"]): p for p in native.to_dict("records")}
            players = []
            for old in frame["players"]:
                actual = native_by_id.get(str(old["id"]))
                if actual is None:
                    continue
                if str(actual["side"]) != old["side"] or int(actual["hp"]) != int(old["hp"]):
                    raise EventReplayUnavailable("Сторона или HP точного среза экипировки не совпали с кадром.")
                player = {**old, **{name: actual[name] for name in PLAYER_EQUIPMENT_FIELDS}}
                if key in TACTICAL_KEYS:
                    player["tick"] = int(actual["tick"])
                players.append(player)
            if len(players) != 10 or sum(p["side"] == "CT" for p in players) != 5:
                raise EventReplayUnavailable("Не совпал состав точного кадра экипировки.")
            values = frame_features(players, request.elapsed, bool(np.any(plants <= request.tick)))
            values.update(equipment_frame_features(players))
            if key in TACTICAL_KEYS:
                try:
                    analysis = tactical_frame_analysis(players, request.elapsed, round_events, int(request.tick),
                                                       zones=tactical_zones, tick_rate=meta["tick_rate"])
                except ValueError as error:
                    raise EventReplayUnavailable(f"Не удалось проверить зоны и состояние C4 текущего кадра: {error}") from error
                values.update(analysis["features"])
                frame["tactical"] = analysis["metadata"]
            frame["equipment"], frame["player_loadouts"] = equipment_display(players)
            frame["equipment_time"] = frame["time"]
            frame["equipment_frozen"] = False
            rows.append({"demo_filename": meta["file"], "demo_sha256": meta["sha256"],
                         "round": int(number), "tick": int(request.tick), **values})
        lengths.append((int(number), len(active)))
    states = pd.DataFrame(rows)
    model_dir = equipment_model_path(root, key).parent
    if state_predictor is not None:
        # Release adapters supply a verified saved predictor; feature construction
        # and final rounding remain identical to the original tactical replay.
        probability = state_predictor(states)
        metrics = dict(metrics_override)
    elif kind in (EQUIPMENT_GRU, EQUIPMENT_MLP):
        if predictor is None:
            if kind == EQUIPMENT_GRU:
                from event_gru_predictor import EventGRUPredictor
                predictor = EventGRUPredictor(model_dir)
            else:
                from state_mlp import StateMLPPredictor
                predictor = StateMLPPredictor(model_dir)
        probability = predictor.predict(states, events) if kind == EQUIPMENT_GRU else predictor.predict(states)
        report = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
        if kind == EQUIPMENT_GRU and report.get("events_sha256") != _sha(dataset / "events/events.parquet"):
            raise EventReplayUnavailable("Журнал событий не совпал с обученной GRU с экипировкой.")
        scores = report["models"]["События + позиции" if kind == EQUIPMENT_GRU else "С позициями"]
        metrics = {"algorithm": scores["algorithm"], "test_accuracy": scores["accuracy"],
                   "test_brier": scores["brier"], "train_matches": report["train_demos"], "test_matches": report["test_demos"]}
    else:
        bundle = joblib.load(equipment_model_path(root, key))
        if key == HGB_REGULARIZED_70:
            from tactical_features import TACTICAL_FEATURES
            if (bundle.get("features") != TACTICAL_FEATURES
                    or tactical_report.get("state_features") != TACTICAL_FEATURES
                    or bundle.get("experiment") != "hgb_regularization"
                    or bundle.get("selected_candidate") != tactical_report.get("selected_candidate")):
                raise EventReplayUnavailable("Схема или вариант HGB с регуляризацией не совпали с сохранённым отчётом.")
        probability = bundle["model"].predict_proba(states[bundle["features"]])[:, list(bundle["model"].classes_).index(1)]
        if key in TUNED_KEYS or key in HGB_KEYS:
            scores = tactical_report["models"]["С позициями"]
            metrics = {"algorithm": scores["algorithm"], "test_accuracy": scores["accuracy"],
                       "test_brier": scores["brier"], "train_matches": tactical_report["train_demos"],
                       "test_matches": tactical_report["test_demos"]}
        else:
            metrics = bundle["metrics"]
    probability = np.asarray(probability, dtype=float)
    if probability.ndim != 1 or len(probability) != len(states) or not np.isfinite(probability).all() or not ((probability >= 0) & (probability <= 1)).all():
        raise EventReplayUnavailable("Модель вернула некорректные вероятности.")
    if probability_mapper is not None:
        probability = np.asarray(probability_mapper.transform(probability), dtype=float)
        if (probability.ndim != 1 or len(probability) != len(states)
                or not np.isfinite(probability).all() or not ((probability >= 0) & (probability <= 1)).all()):
            raise EventReplayUnavailable("Калибратор вернул некорректные вероятности.")
    if metrics_override is not None:
        metrics = dict(metrics_override)
    cursor = 0
    for number, count in lengths:
        _apply_probabilities(replays[number], probability[cursor:cursor + count])
        replays[number]["model_metrics"] = metrics
        replays[number]["equipment_context"] = {"source_sha256": meta["sha256"], "exact_ticks": True}
        # The predictor stops at the outcome; do not invent post-round inventories.
        replay = replays[number]
        active = [f for f in replay["frames"] if f["time"] < replay.get("outcome_time", replay["duration"])]
        for frame in replay["frames"]:
            if frame["time"] >= replay.get("outcome_time", replay["duration"]):
                for field in ("equipment", "player_loadouts", "equipment_time"):
                    frame[field] = active[-1][field]
                frame["equipment_frozen"] = True
        if key in TACTICAL_KEYS:
            for frame in replay["frames"]:
                if frame["time"] >= replay.get("outcome_time", replay["duration"]):
                    frame["tactical"] = active[-1]["tactical"]
            replay["tactical_zones"] = tactical_zones
            replay["tactical_context"] = {"zones_sha256": tactical_report["zones_sha256"],
                                           "coordinate_precision": "0.1 radar pixel; 2D only",
                                           "events_policy": "tick <= current frame tick"}
            if key in TUNED_KEYS or key in HGB_KEYS:
                replay["tuning_context"] = {"selected_candidate": tactical_report.get("selected_candidate"),
                                             "selected_parameters": tactical_report.get("selected_parameters", {}),
                                             "selection_criterion": "train-only OOF unweighted accuracy",
                                             "decision_threshold": .5}
        if kind == EQUIPMENT_GRU:
            replays[number]["event_context"] = {"source_sha256": meta["sha256"],
                                                "events_in_round": int(events["round"].eq(number).sum())}
        cursor += count
    return replays
