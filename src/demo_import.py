"""Local Mirage demo import, with durable background jobs and portable sidecars.

No research registry, training table or model is modified. A completed package
has an index, all playable rounds, exact-tick equipment and the causal event
schema already used by the saved models. Uploaded demos stay under the ignored
data/local_replays directory.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

IMPORT_SCHEMA_VERSION = 1
ACTIVE_STATES = {"queued", "running", "cancel_requested"}
PRIMARY_KEYS = {"tuned_position_70", "hgb_regularized_70", "tuned_mlp_70"}


class ImportCancelled(Exception):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _job_root(root):
    return Path(root).resolve() / "data/local_replays/.jobs"


def _job_dir(root, job_id):
    if not re.fullmatch(r"[0-9a-f]{64}", str(job_id)):
        raise ValueError("Некорректный номер обработки")
    return _job_root(root) / job_id


def _alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value == 259)
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError):
        return False


def read_job(root, job_id):
    path = _job_dir(root, job_id) / "status.json"
    if not path.is_file():
        return None
    status = json.loads(path.read_text(encoding="utf-8"))
    if status["state"] in ACTIVE_STATES:
        age = time.time() - datetime.fromisoformat(status["updated_at"]).timestamp()
        if (status.get("pid") and not _alive(status["pid"])) or (not status.get("pid") and age > 120):
            status.update(state="failed", message="Обработка прервалась. Можно запустить её повторно.", updated_at=_now())
            _json(path, status)
        elif (path.parent / "cancel.request").exists():
            status = {**status, "state": "cancel_requested", "message": "Отмена после текущего шага обработки…"}
    return status


def list_jobs(root):
    directory = _job_root(root)
    statuses = []
    if directory.exists():
        for path in directory.glob("*/status.json"):
            try:
                status = read_job(root, path.parent.name)
                if status is not None:
                    statuses.append(status)
            except (ValueError, OSError, KeyError):
                continue
    return sorted(statuses, key=lambda item: item["created_at"], reverse=True)


def cancel_import(root, job_id):
    directory = _job_dir(root, job_id)
    status = read_job(root, job_id)
    if status and status["state"] in ACTIVE_STATES:
        (directory / "cancel.request").write_text(_now(), encoding="utf-8")
        # Worker owns status.json; the marker avoids concurrent status rewrites.
        return {**status, "state": "cancel_requested", "message": "Отмена после текущего шага обработки…"}
    return status


def _safe_name(filename):
    name = str(filename or "match.dem").replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    if not name.lower().endswith(".dem"):
        raise ValueError("Выберите файл .dem, а не архив или видео")
    if name.split(".", 1)[0].upper() in {"CON", "PRN", "AUX", "NUL", *[f"COM{i}" for i in range(1, 10)], *[f"LPT{i}" for i in range(1, 10)]}:
        name = "match_" + name
    return name[:170 - 4] + ".dem" if len(name) > 170 else name


def reserved_import_source(root, source_name, digest):
    """Respect sealed roles before collection as well as after extraction."""
    data = Path(root) / "data"
    registries = [*data.glob("position_dataset_*/position_demos.json"),
                  *data.glob("position_dataset_*/demo_sources.json")]
    for registry in registries:
        saved = json.loads(registry.read_text(encoding="utf-8"))
        items = saved.get("demos", []) if isinstance(saved, dict) else saved
        for item in items:
            name = item.get("file", item.get("filename", ""))
            expected = item.get("sha256", item.get("expected_sha256"))
            match = expected == digest if digest else (
                name == source_name or name.split("__", 1)[-1] == source_name)
            if match and item.get("split") in {"holdout", "sealed_test", "fresh_holdout"}:
                return True
    return False


def start_import(root, source_path=None, upload=None, filename=None):
    """Start/reuse a background job. upload is a seekable file-like object.

    Returns job_id/state/progress/message/output_dir. Call read_job for polling;
    completed output_dir can be passed directly to the existing replay loader.
    """
    root = Path(root).resolve()
    if (source_path is None) == (upload is None):
        raise ValueError("Укажите либо файл на диске, либо загруженную демку")
    if upload is not None:
        name = _safe_name(filename or getattr(upload, "name", "match.dem"))
        directory = root / "data/local_replays/.uploads" / uuid.uuid4().hex
        directory.mkdir(parents=True)
        source = directory / name
        upload.seek(0)
        total = 0
        try:
            with source.open("xb") as stream:
                while chunk := upload.read(8 * 1024 * 1024):
                    total += len(chunk)
                    if total > 8 * 1024**3 or shutil.disk_usage(directory).free < len(chunk) + 256 * 1024**2:
                        raise ValueError("Недостаточно места или файл больше 8 ГБ")
                    stream.write(chunk)
        except Exception:
            source.unlink(missing_ok=True)  # Only this attempt's own partial upload.
            directory.rmdir()
            raise
    else:
        source = Path(str(source_path).strip().strip('"')).expanduser().resolve()
        if not source.is_file():
            raise ValueError("Файл не найден. Проверьте полный путь к .dem")
        name = _safe_name(source.name)
    try:
        if source.stat().st_size < 16:
            raise ValueError("Файл .dem пустой или повреждён")
        with source.open("rb") as stream:
            if not stream.read(8).startswith(b"PBDEMS2"):
                raise ValueError("Нужна запись CS2 (.dem), а не CS:GO, ZIP или другой файл")
        if shutil.disk_usage(root).free < 512 * 1024**2:
            raise ValueError("Для обработки нужно хотя бы 512 МБ свободного места")
        digest = file_sha256(source)
        if reserved_import_source(root, name, digest):
            raise ValueError("Эта демка зарезервирована для независимой проверки. Её просмотр пока закрыт")
    except Exception:
        # Before job creation this copy has no owner and cannot be retried from
        # the job list. Remove only the upload saved by this exact call.
        if upload is not None and source.parent.parent == root / "data/local_replays/.uploads":
            source.unlink(missing_ok=True)
            source.parent.rmdir()
        raise
    directory = _job_dir(root, digest)
    directory.mkdir(parents=True, exist_ok=True)
    status = read_job(root, digest)
    valid_complete = False
    if status and status["state"] == "complete" and imported_package_ready(status["output_dir"]):
        try:
            package_index = json.loads((Path(status["output_dir"]) / "index.json").read_text(encoding="utf-8"))
            local_import_metadata(status["output_dir"], package_index)
            valid_complete = True
        except (ValueError, OSError):
            pass
    if status and (status["state"] in ACTIVE_STATES or valid_complete):
        # This is only our freshly saved duplicate upload, never a user file.
        if upload is not None and source.parent.parent == root / "data/local_replays/.uploads":
            source.unlink()
            source.parent.rmdir()
        return status
    lock = directory / "launch.lock"
    if lock.exists() and time.time() - lock.stat().st_mtime > 120:
        lock.unlink()  # A launch lock is held only around the short Popen call.
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise ValueError("Эта демка уже запускается. Обновите состояние через несколько секунд") from None
    try:
        os.close(descriptor)
        # Only this job's own cooperative marker is reset on an explicit retry.
        (directory / "cancel.request").unlink(missing_ok=True)
        attempt = uuid.uuid4().hex[:8]
        output = root / "data/local_replays" / f"import_{digest[:16]}_{attempt}"
        status = {"job_id": digest, "state": "queued", "progress": 0.0,
                  "message": "Демка ожидает обработки", "source_path": str(source),
                  "source_name": name, "output_dir": str(output), "created_at": _now(),
                  "updated_at": _now(), "attempt": attempt, "pid": None}
        _json(directory / "status.json", status)
        logfile = directory / f"worker_{attempt}.log"
        with logfile.open("wb") as log:
            subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", digest,
                              "--root", str(root)], cwd=root, stdout=log, stderr=subprocess.STDOUT,
                             creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        return status
    finally:
        lock.unlink(missing_ok=True)


def imported_package_ready(replay_dir, index=None):
    """Lightweight package recognition; prediction separately verifies hashes."""
    try:
        directory = Path(replay_dir).resolve()
        index = index or json.loads((directory / "index.json").read_text(encoding="utf-8"))
        meta = json.loads((directory / "import_manifest.json").read_text(encoding="utf-8"))
        names = ["radar.png", "equipment.parquet", "events.parquet", *[r["file"] for r in index["rounds"]]]
        numbers = [r["round"] for r in index["rounds"]]
        return bool(index.get("import_schema_version") == IMPORT_SCHEMA_VERSION
                    and index.get("map") == meta.get("map") == "de_mirage"
                    and index.get("source_sha256") == meta.get("sha256")
                    and meta.get("complete") is True and index.get("rounds")
                    and len(numbers) == len(set(numbers)) and index.get("default_round") in numbers
                    and set(names) <= set(meta.get("files_sha256", {}))
                    and all((directory / name).resolve().parent == directory and (directory / name).is_file() for name in names))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def local_import_metadata(replay_dir, index):
    if not imported_package_ready(replay_dir, index):
        raise ValueError("Локальная демка ещё не обработана или её файлы неполны")
    directory = Path(replay_dir).resolve()
    meta = json.loads((directory / "import_manifest.json").read_text(encoding="utf-8"))
    for name, expected in meta["files_sha256"].items():
        path = (directory / name).resolve()
        if path.parent != directory or not path.is_file() or file_sha256(path) != expected:
            raise ValueError("Файлы локального повтора изменились. Повторите импорт демки")
    return meta


def prepare_import(source, output, root, *, progress=None, cancelled=None, expected_sha=None):
    """Synchronous extractor used by the worker and integration verification."""
    import pandas as pd
    import polars as pl
    from awpy import Demo, data
    from equipment_features import SCHEMA_VERSION, PLAYER_EQUIPMENT_FIELDS, UTILITY_FIELDS, player_equipment
    from extract_event_dataset import extract_one
    from event_schema import MAP_ASSET_VERSION

    source, output, root = Path(source).resolve(), Path(output).resolve(), Path(root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "index.json").exists():
        raise ValueError("Готовый повтор не перезаписывается")
    def step(message, fraction):
        if cancelled and cancelled():
            raise ImportCancelled()
        if progress:
            progress(message, fraction)
    step("Проверяем запись и карту", .04)
    digest = file_sha256(source)
    if expected_sha and digest != expected_sha:
        raise ValueError("Исходный файл изменился после выбора. Запустите импорт заново")
    demo = Demo(source)
    if demo.header["map_name"] != "de_mirage":
        raise ValueError("Модели пока поддерживают только Mirage. Выберите демку de_mirage")
    rate = float(demo.tick_rate)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Не удалось прочитать частоту кадров демки")
    step("Читаем границы раундов", .10)
    raw = demo.rounds.to_dicts()
    rounds = [r for r in raw if r.get("freeze_end_tick") is not None
              and r.get("end_tick") is not None and r["end_tick"] > r["freeze_end_tick"]
              and not r.get("is_knife_round", False) and r.get("winner_side") in {"ct", "t", "CT", "T", "counter-terrorist", "terrorist"}]
    rounds.sort(key=lambda item: item["freeze_end_tick"])
    if not rounds:
        raise ValueError("В записи нет завершённых соревновательных раундов")
    starts = demo.snapshots(ticks=[int(r["freeze_end_tick"]) for r in rounds])
    rosters, accepted, excluded = {}, [], []
    for r in rounds:
        start = starts.filter(pl.col("tick") == int(r["freeze_end_tick"]), pl.col("health") > 0)
        ids = {side: set(start.filter(pl.col("side") == side)["steamid"].drop_nulls().to_list())
               for side in ("counter-terrorist", "terrorist")}
        if any(len(group) != 5 for group in ids.values()) or len(set.union(*ids.values())) != 10:
            excluded.append({"round": int(r["round_num"]), "reason": "Нет полного состава 5 на 5 в начале раунда"})
            continue
        rosters[int(r["round_num"])] = set.union(*ids.values())
        accepted.append(r)
    rounds = accepted
    if not rounds:
        raise ValueError("Моделям нужны раунды с составом 5 на 5; подходящих раундов не найдено")
    step("Извлекаем позиции и снаряжение игроков", .20)
    requested = {}
    for r in rounds:
        start, end = int(r["freeze_end_tick"]), int(r["end_tick"])
        official = max(end, int(r.get("official_end_tick") or end))
        ticks = sorted(set([start + round(i * rate) for i in range(math.ceil((official - start) / rate))]
                           + [official - 1]))
        requested[int(r["round_num"])] = ticks
    snapshots = demo.snapshots(ticks=sorted({tick for ticks in requested.values() for tick in ticks}))
    by_tick = {int(key[0] if isinstance(key, tuple) else key): group.to_dicts()
               for key, group in snapshots.group_by("tick", maintain_order=True)}
    map_meta = data.map_data(MAP_ASSET_VERSION)["de_mirage"]
    kills, bomb = demo.kills, demo.bomb
    replays, equipment_rows, requests, missing_frames = {}, [], [], []
    for position, r in enumerate(rounds):
        number = int(r["round_num"])
        start, end = int(r["freeze_end_tick"]), int(r["end_tick"])
        official = max(end, int(r.get("official_end_tick") or end))
        frames = []
        for tick in requested[number]:
            natives = [p for p in by_tick.get(tick, []) if p["steamid"] in rosters[number]]
            if len(natives) != 10 or len({p["steamid"] for p in natives}) != 10:
                missing_frames.append({"round": number, "tick": tick, "reason": "Отсутствует полный точный кадр"})
                continue
            entries = []
            for p in natives:
                if p["x"] is None or p["y"] is None or not math.isfinite(p["x"]) or not math.isfinite(p["y"]):
                    raise ValueError(f"Раунд {number}: отсутствуют координаты игрока")
                hp = int(p["health"] or 0)
                if hp > 0 and any(p[f] is None for f in ["armor", "has_helmet", *UTILITY_FIELDS]):
                    raise ValueError(f"Раунд {number}: отсутствует текущее снаряжение живого игрока")
                side = {"counter-terrorist": "CT", "terrorist": "T"}.get(p["side"])
                if side is None:
                    raise ValueError(f"Раунд {number}: неизвестная сторона игрока")
                entry = {"id": str(p["steamid"]), "name": p["name"] or "Игрок", "side": side,
                         "x": round((p["x"] - map_meta["pos_x"]) / map_meta["scale"], 1),
                         "y": round((map_meta["pos_y"] - p["y"]) / map_meta["scale"], 1),
                         "hp": hp, "armor": int(p["armor"] or 0), "bomb": bool(p["has_bomb"]),
                         "helmet": bool(p["has_helmet"]), "defuse_kit": bool(p["has_defuser"]),
                         "defusing": bool(p["is_defusing"]), "equipment_value": int(p["equipment_value"] or 0),
                         **{f: int(p[f] or 0) for f in UTILITY_FIELDS}}
                entries.append(entry)
                if tick < end:
                    equipment_rows.append({"round": number, "tick": tick, "steamid": str(p["steamid"]),
                                           "side": side, "hp": hp, **player_equipment(p)})
            if sum(p["side"] == "CT" for p in entries) != 5:
                raise ValueError(f"Раунд {number}: неполные стороны 5 на 5")
            frames.append({"tick": tick, "time": round((tick - start) / rate, 2), "players": entries})
            if tick < end:
                requests.append({"round": number, "tick": tick})
        if not any(frame["tick"] < end for frame in frames):
            raise ValueError(f"Раунд {number}: нет полных кадров до определения исхода")
        events = [{"time": round((p["tick"] - start) / rate, 2), "tick": int(p["tick"]), "type": "kill",
                   "text": f"{p['attacker_name'] or 'Неизвестно'} → {p['victim_name'] or 'игрок'}"}
                  for p in kills.filter(pl.col("tick").is_between(start, end)).iter_rows(named=True)]
        for p in bomb.filter(pl.col("tick").is_between(start, end)).iter_rows(named=True):
            if p["event"] in {"finish_plant", "defuse"}:
                events.append({"time": round((p["tick"] - start) / rate, 2), "tick": int(p["tick"]),
                               "type": p["event"], "site": p["bombsite"] if p["event"] == "finish_plant" else None,
                               "text": f"Бомба установлена на {p['bombsite']}" if p["event"] == "finish_plant" else "Бомба обезврежена"})
        events.sort(key=lambda e: e["time"])
        replays[number] = {"map": "de_mirage", "round": number, "duration": round((official - start) / rate, 2),
                           "outcome_time": round((end - start) / rate, 2), "winner": r["winner_side"],
                           "reason": r["reason_name"], "frames": frames, "events": events}
        step(f"Подготовлен раунд {position + 1} из {len(rounds)}", .25 + .30 * (position + 1) / len(rounds))
    request_frame = pd.DataFrame(requests)
    signature = hashlib.sha256(request_frame[["round", "tick"]].to_numpy(dtype="int64").tobytes()).hexdigest()
    step("Собираем события и состояние C4", .60)
    event_path, event_meta = extract_one(({"file": source.name, "sha256": digest, "split": "user_import", "cohort": "local"},
                                         sorted(replays), signature, str(source), str(output / "event_cache")), demo=demo)
    shutil.copyfile(event_path, output / "events.parquet")
    pd.DataFrame(equipment_rows, columns=["round", "tick", "steamid", "side", "hp", *PLAYER_EQUIPMENT_FIELDS]).to_parquet(output / "equipment.parquet", index=False)
    # The bundled radar avoids a network requirement for a normal Mirage import.
    radar = root / "data/sample_replay/radar.png"
    shutil.copyfile(radar if radar.is_file() else data.radar_path("de_mirage", version=MAP_ASSET_VERSION), output / "radar.png")
    step("Проверяем полноту матча", .88)
    round_index = []
    for number, replay in replays.items():
        name = f"round_{number}.json"
        _json(output / name, replay)
        round_index.append({"round": number, "file": name, "duration": replay["duration"],
                            "events": len(replay["events"]), "has_plant": any(e["type"] == "finish_plant" for e in replay["events"])})
    names = ["radar.png", "equipment.parquet", "events.parquet", *[r["file"] for r in round_index]]
    meta = {**event_meta, "schema_version": IMPORT_SCHEMA_VERSION, "map": "de_mirage", "complete": True,
            "equipment_schema_version": SCHEMA_VERSION, "requests_sha256": signature,
            "frames": len(requests), "player_rows": len(equipment_rows), "excluded_rounds": excluded,
            "missing_frames": missing_frames, "requested_frames": sum(map(len, requested.values())),
            "files_sha256": {name: file_sha256(output / name) for name in names},
            "policy": "Exact native ticks, 1-second replay; no nearest or future filling; source is not added to training"}
    _json(output / "import_manifest.json", meta)
    index = {"import_schema_version": IMPORT_SCHEMA_VERSION, "map": "de_mirage", "source_demo": source.name,
             "source_sha256": digest, "rounds": round_index, "default_round": round_index[0]["round"],
             "excluded_rounds": excluded, "tick_rate": rate}
    index["missing_frames"] = len(missing_frames)
    if file_sha256(source) != digest:
        raise ValueError("Исходная демка изменилась во время обработки")
    step("Сохраняем готовый матч", .98)
    _json(output / "index.json", index)  # Publish only a complete package.
    return index


def _worker(root, job_id):
    root = Path(root).resolve()
    directory = _job_dir(root, job_id)
    path = directory / "status.json"
    status = json.loads(path.read_text(encoding="utf-8"))
    status.update(pid=os.getpid(), state="running", message="Запускаем обработку", updated_at=_now())
    _json(path, status)
    def progress(message, fraction):
        status.update(message=message, progress=float(fraction), updated_at=_now())
        _json(path, status)
    try:
        if reserved_import_source(root, status["source_name"], job_id):
            raise ValueError("Демка зарезервирована для независимой проверки")
        index = prepare_import(status["source_path"], status["output_dir"], root, progress=progress,
                               cancelled=lambda: (directory / "cancel.request").exists(), expected_sha=job_id)
        status.update(state="complete", progress=1.0, message=f"Готово: {len(index['rounds'])} раундов Mirage",
                      rounds=len(index["rounds"]), excluded_rounds=index["excluded_rounds"])
    except ImportCancelled:
        status.update(state="cancelled", message="Обработка отменена. Можно запустить заново")
    except Exception as error:
        status.update(state="failed", message=str(error) or type(error).__name__, error_type=type(error).__name__)
        import traceback
        traceback.print_exc()
    status["updated_at"] = _now()
    _json(path, status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    _worker(args.root, args.worker)
