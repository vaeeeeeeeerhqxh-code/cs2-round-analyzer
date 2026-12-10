"""Скачать выбранные реальные .dem по закреплённому манифесту источников."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent


def download(item):
    filename = item["filename"]
    if Path(filename).name != filename or not filename.endswith(".dem"):
        raise ValueError(f"Недопустимое имя {filename}")
    target = ROOT / "demos" / filename
    target.parent.mkdir(exist_ok=True)
    expected_sha = item.get("expected_sha256")
    if target.exists():
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if target.stat().st_size == item["expected_bytes"] and (not expected_sha or digest == expected_sha):
            print(f"Уже скачан: {filename}", flush=True)
            return
        raise ValueError(f"Существующий файл не совпадает: {filename}")
    partial = target.with_suffix(".dem.part")
    for attempt in range(3):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            # Ограниченные диапазоны можно повторить после сетевой задержки,
            # не скачивая многосотмегабайтную демку заново.
            while offset < item["expected_bytes"]:
                end = min(offset + 16 * 1024 * 1024 - 1, item["expected_bytes"] - 1)
                headers = {"Range": f"bytes={offset}-{end}"}
                started = time.monotonic()
                url = item["url"] + f"?download=true&offset={offset}"
                with requests.get(url, headers=headers, stream=True, timeout=(20, 30)) as response:
                    response.raise_for_status()
                    expected_range = f"bytes {offset}-{end}/{item['expected_bytes']}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected_range:
                        raise ValueError(f"Сервер вернул другой диапазон: {filename}")
                    with partial.open("ab") as output:
                        for block in response.iter_content(65536):
                            output.write(block)
                            if time.monotonic() - started > 90:
                                raise requests.Timeout("Диапазон загружается дольше 90 секунд")
                offset = partial.stat().st_size
                print(f"Загрузка: {filename}: {offset / item['expected_bytes']:.0%}", flush=True)
            if partial.stat().st_size != item["expected_bytes"]:
                raise ValueError(f"Неполная загрузка {filename}: {partial.stat().st_size}")
            with partial.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if expected_sha and digest != expected_sha:
                raise ValueError(f"SHA-256 не совпал: {filename}")
            with partial.open("rb") as stream:
                if stream.read(8) != b"PBDEMS2\x00":
                    raise ValueError(f"Файл не является CS2 demo: {filename}")
            partial.replace(target)
            print(f"Скачан и проверен: {filename} ({target.stat().st_size / 1e6:.1f} MB)", flush=True)
            return
        except (requests.RequestException, ValueError) as error:
            print(f"Попытка {attempt + 1}: {filename}: {error}", flush=True)
            if attempt == 2:
                raise
            time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "demo_sources.json")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers должен быть положительным")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    items = manifest["demos"] if isinstance(manifest, dict) else manifest
    if len({item["filename"] for item in items}) != len(items):
        raise ValueError("Манифест содержит повторяющиеся имена файлов")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(download, items))
