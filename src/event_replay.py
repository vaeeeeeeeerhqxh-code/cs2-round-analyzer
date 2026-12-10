"""Прогноз событийной модели для настоящих кадров уже извлечённого матча."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from position_features import frame_features

GRU_MODEL_KEY = "event_gru"
VARIANT = "События + позиции"


class EventReplayUnavailable(ValueError):
    """Для повтора нет проверенного полного журнала событий."""


def artifact_folder(root):
    return Path(root) / "data" / "position_dataset_50" / "event_gru"


def artifact_files(root):
    model_dir = artifact_folder(root)
    return [model_dir / name for name in (
        "model.keras", "tokenizer.json", "state_scaler.npz", "metrics.json",
    )] + [Path(root) / "data" / "position_dataset_50" / "events" / name
          for name in ("events.parquet", "event_manifest.json")]


def artifacts_ready(root):
    return all(path.is_file() for path in artifact_files(root))


def artifact_revision(root):
    return tuple(path.stat().st_mtime_ns for path in artifact_files(root))


def source_metadata(root, source_demo, source_sha256=None):
    """Имя может быть исходным или содержать префикс match_id; неоднозначность запрещена."""
    root = Path(root)
    if not source_demo:
        raise EventReplayUnavailable("У этого повтора не указан исходный файл демки.")
    name = Path(source_demo).name
    items = json.loads((root / "data" / "position_dataset_50" / "position_demos.json").read_text(encoding="utf-8"))
    matches = [item for item in items if item["file"] == name]
    if not matches:
        matches = [item for item in items if item["file"].split("__", 1)[-1] == name]
    if source_sha256:
        matches = [item for item in matches if item["sha256"] == source_sha256]
    if len(matches) != 1:
        raise EventReplayUnavailable("Для этой демки нет однозначного полного журнала среди наших 50 матчей.")
    selected = matches[0]
    manifest = json.loads((root / "data" / "position_dataset_50" / "events" / "event_manifest.json").read_text(encoding="utf-8"))
    event_meta = [item for item in manifest.get("files", [])
                  if item.get("sha256", item.get("demo_sha256")) == selected["sha256"]]
    if len(event_meta) != 1:
        raise EventReplayUnavailable("Метаданные полного журнала этой демки не найдены.")
    return {**selected, **event_meta[0], "sha256": selected["sha256"], "file": selected["file"]}


def replay_model_metrics(report):
    scores = report["models"][VARIANT]
    return {"algorithm": scores["algorithm"], "test_accuracy": scores["accuracy"],
            "test_brier": scores["brier"], "train_matches": report["train_demos"],
            "test_matches": report["test_demos"]}


def _apply_probabilities(replay, probabilities):
    outcome = replay.get("outcome_time", replay["duration"])
    active = [frame for frame in replay["frames"] if frame["time"] < outcome]
    if len(active) != len(probabilities) or not active:
        raise EventReplayUnavailable("Не совпало число активных кадров и прогнозов GRU.")
    for frame, probability in zip(active, probabilities):
        frame["ct_probability"] = round(float(probability), 4)
    for frame in replay["frames"]:
        if frame["time"] >= outcome:
            frame["ct_probability"] = active[-1]["ct_probability"]
    measured = []
    for event in replay["events"]:
        before = next((frame for frame in reversed(active) if frame["time"] < event["time"]), None)
        after = next((frame for frame in active if frame["time"] >= event["time"]), None)
        if before is None or after is None or after["time"] - before["time"] > 2.1:
            continue
        event["delta_pp"] = round(100 * (after["ct_probability"] - before["ct_probability"]), 1)
        event["after_time"] = after["time"]
        measured.append(event)
    largest = max(measured, key=lambda event: abs(event["delta_pp"]), default=None)
    replay["summary"] = {
        "initial_ct_probability": active[0]["ct_probability"],
        "biggest_event": ({key: largest[key] for key in ("time", "after_time", "text", "type", "delta_pp")}
                          if largest else None),
    }
    return replay


def predict_event_match(root, index, replays, predictor):
    """Собрать все активные кадры матча и выполнить один пакетный прогноз."""
    root = Path(root)
    meta = source_metadata(root, index.get("source_demo"), index.get("source_sha256"))
    digest, rate = meta["sha256"], float(meta["tick_rate"])
    # Старые JSON округляют секунды до сотых. Ниже 100 Hz это позволяет
    # однозначно восстановить целый tick; для других записей нужны явные ticks.
    if not rate > 0 or not np.isfinite(rate):
        raise EventReplayUnavailable("Некорректный tick rate исходной записи.")
    if rate >= 100 and any("tick" not in frame for replay in replays.values() for frame in replay["frames"]):
        raise EventReplayUnavailable("Для этого tick rate нужно заново извлечь повтор с точными ticks.")
    event_path = root / "data" / "position_dataset_50" / "events" / "events.parquet"
    report_path = artifact_folder(root) / "metrics.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        with event_path.open("rb") as stream:
            digest_events = hashlib.file_digest(stream, "sha256").hexdigest()
        if report.get("events_sha256") != digest_events:
            raise EventReplayUnavailable("Журнал событий изменился после обучения GRU. Нужна согласованная версия модели и данных.")
    events = pd.read_parquet(event_path, filters=[("demo_sha256", "==", digest)])
    players = pd.read_parquet(root / "data" / "position_dataset_50" / "player_positions.parquet",
                              filters=[("demo_sha256", "==", digest)])
    boundaries = {int(item["round"]): item for item in meta.get("round_boundaries", [])}
    rows, lengths = [], []
    for number, replay in replays.items():
        number = int(number)
        current_events = events.loc[events["round"].eq(number)]
        starts = current_events.loc[current_events.event_type.eq("START"), "tick"]
        if len(starts) != 1 or number not in boundaries:
            raise EventReplayUnavailable(f"Для раунда {number} нет проверенной границы начала.")
        start, boundary = int(starts.iloc[0]), boundaries[number]
        if start != int(boundary["start_tick"]):
            raise EventReplayUnavailable("Начало журнала не совпало с началом раунда.")
        expected_outcome = (int(boundary["end_tick"]) - start) / rate
        if abs(expected_outcome - replay.get("outcome_time", replay["duration"])) > 0.011:
            raise EventReplayUnavailable("Граница исхода не совпала: повтор и журнал относятся к разным записям.")
        roster = players.loc[players["round"].eq(number) & players.tick.eq(start)]
        roster_ids = set(roster.steamid.astype(str))
        if len(roster_ids) != 10:
            raise EventReplayUnavailable("Не найден состав из десяти игроков в начале раунда.")
        plants = current_events.loc[current_events.event_type.eq("BOMB_PLANT"), "tick"].to_numpy()
        active = [frame for frame in replay["frames"] if frame["time"] < replay.get("outcome_time", replay["duration"])]
        for frame in active:
            tick = int(frame["tick"]) if "tick" in frame else start + int(round(float(frame["time"]) * rate))
            if abs((tick - start) / rate - float(frame["time"])) > 0.0051:
                raise EventReplayUnavailable("Время кадра не совпало с его точным tick.")
            if not start <= tick < int(boundary["end_tick"]):
                raise EventReplayUnavailable("Активный кадр оказался вне границ раунда.")
            real_players = [player for player in frame["players"] if str(player["id"]) in roster_ids]
            if (len(real_players) != 10 or len({str(p["id"]) for p in real_players}) != 10
                    or sum(p["side"] == "CT" for p in real_players) != 5):
                raise EventReplayUnavailable("В кадре не удалось сопоставить десять игроков с составом раунда.")
            values = frame_features(real_players, (tick - start) / rate, bool(np.any(plants <= tick)))
            rows.append({"demo_filename": meta["file"], "demo_sha256": digest,
                         "round": number, "tick": tick, **values})
        lengths.append((number, len(active)))
    if not rows:
        raise EventReplayUnavailable("В повторе нет активных кадров для прогноза.")
    probabilities = np.asarray(predictor.predict(pd.DataFrame(rows), events), dtype=float).reshape(-1)
    if len(probabilities) != len(rows) or not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise EventReplayUnavailable("GRU вернула некорректные вероятности.")
    cursor = 0
    for number, count in lengths:
        _apply_probabilities(replays[number], probabilities[cursor:cursor + count])
        replays[number]["event_context"] = {"source_sha256": digest,
                                            "events_in_round": int(events["round"].eq(number).sum())}
        cursor += count
    return replays
