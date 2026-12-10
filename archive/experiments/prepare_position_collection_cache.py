"""Разбирать новые демки по мере загрузки, не меняя опубликованный набор."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "position_cache"
SECONDS = 5.0
SCHEMA = 4


def load_items(sources, cohort):
    manifest = json.loads(sources.read_text(encoding="utf-8"))
    items = [item for item in manifest["demos"] if item.get("cohort") == cohort]
    if not items:
        raise ValueError(f"Нет демок с cohort={cohort}")
    names = [item["filename"] for item in items]
    if len(names) != len(set(names)):
        raise ValueError("Повторяющиеся имена в выбранной части манифеста")
    for item in items:
        name = item["filename"]
        if Path(name).name != name or not name.endswith(".dem"):
            raise ValueError(f"Недопустимое имя демки: {name}")
        digest = item["expected_sha256"]
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError(f"Недопустимый SHA-256: {name}")
        if item["split"] not in ("train", "test") or item["expected_bytes"] <= 0:
            raise ValueError(f"Некорректное разделение или размер: {name}")
    return items


def paths(item):
    prefix = CACHE / f"{item['expected_sha256']}_v{SCHEMA}_{SECONDS:g}"
    return Path(f"{prefix}_states.parquet"), Path(f"{prefix}_players.parquet"), Path(f"{prefix}.json")


def verify_demo(item):
    path = ROOT / "demos" / item["filename"]
    if path.stat().st_size != item["expected_bytes"]:
        raise ValueError(f"Размер не совпал: {path.name}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != item["expected_sha256"]:
        raise ValueError(f"SHA-256 не совпал: {path.name}")
    with path.open("rb") as stream:
        if stream.read(8) != b"PBDEMS2\x00":
            raise ValueError(f"Не CS2 demo: {path.name}")
    return path


def extract_one(item):
    # Тяжёлые библиотеки загружаются только в отдельном короткоживущем процессе.
    from awpy import data
    from build_position_dataset import SCHEMA as BUILDER_SCHEMA, extract

    if SCHEMA != BUILDER_SCHEMA:
        raise ValueError("Версия кеша не совпадает с build_position_dataset.py")
    path = verify_demo(item)
    CACHE.mkdir(parents=True, exist_ok=True)
    state_path, player_path, meta_path = paths(item)
    if all(p.exists() for p in (state_path, player_path, meta_path)):
        print(f"Кеш уже готов: {path.name}", flush=True)
        return
    print(f"Извлечение: {path.name}", flush=True)
    started = time.monotonic()
    states, players, diagnostics = extract(
        path, item["expected_sha256"], item["split"], SECONDS,
        data.map_data(2000950)["de_mirage"],
    )
    if states.duplicated(["demo_sha256", "tick"]).any() or len(players) != 10 * len(states):
        raise ValueError(f"Нарушена полнота извлечённых кадров: {path.name}")
    temporary = [p.with_name(f"{p.name}.{os.getpid()}.tmp") for p in (state_path, player_path, meta_path)]
    try:
        states.to_parquet(temporary[0], index=False)
        players.to_parquet(temporary[1], index=False)
        temporary[2].write_text(json.dumps(diagnostics), encoding="utf-8")
        # Метаданные публикуются последними: неполный кеш не считается готовым.
        for tmp, target in zip(temporary, (state_path, player_path, meta_path)):
            tmp.replace(target)
    finally:
        for tmp in temporary:
            tmp.unlink(missing_ok=True)
    print(f"Кеш готов: {path.name}: {len(states)} состояний, "
          f"{states['round'].nunique()} раундов, пропусков {diagnostics['skipped']}, "
          f"{time.monotonic() - started:.1f} с", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT / "data" / "position_dataset_50" / "demo_sources.json")
    parser.add_argument("--cohort", default="expansion_50_train")
    parser.add_argument("--wait-seconds", type=float, default=3600)
    parser.add_argument("--extract-one", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.wait_seconds < 0:
        parser.error("--wait-seconds не может быть отрицательным")
    sources = args.sources.resolve()
    items = load_items(sources, args.cohort)
    if args.extract_one:
        selected = [item for item in items if item["filename"] == args.extract_one]
        if len(selected) != 1:
            raise ValueError("--extract-one отсутствует в выбранном манифесте")
        extract_one(selected[0])
        return

    deadline = time.monotonic() + args.wait_seconds
    pending = {item["filename"]: item for item in items}
    completed = 0
    print(f"Ожидаем и разбираем {len(items)} демок; опубликованные таблицы и модели не меняются.", flush=True)
    while pending:
        ready = [item for item in pending.values() if (ROOT / "demos" / item["filename"]).is_file()]
        if not ready:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Не дождались {len(pending)} демок: {', '.join(pending)}")
            time.sleep(min(5, max(0, deadline - time.monotonic())))
            continue
        for item in ready:
            # Проверку в дочернем процессе выполняем даже для уже готового кеша.
            subprocess.run([
                sys.executable, str(Path(__file__).resolve()), "--sources", str(sources),
                "--cohort", args.cohort, "--extract-one", item["filename"],
            ], check=True, cwd=ROOT)
            if not all(path.exists() for path in paths(item)):
                raise ValueError(f"Дочерний процесс не создал полный кеш: {item['filename']}")
            del pending[item["filename"]]
            completed += 1
            print(f"Обработано {completed}/{len(items)}: {item['filename']}", flush=True)
    print(f"Готовы кеши всех {len(items)} новых демок. Для объединения запустите build_position_dataset.py.", flush=True)


if __name__ == "__main__":
    main()
