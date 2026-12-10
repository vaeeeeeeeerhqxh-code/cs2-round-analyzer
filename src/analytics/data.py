"""Чтение исходных таблиц, проверка кадров и прогноз сохранённой модели."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from project_paths import ROOT, project_file

STATES = ROOT / "data/position_states.parquet"
PLAYERS = ROOT / "data/player_positions.parquet"
RADAR = ROOT / "data/sample_replay/radar.png"
MODELS = {
    "С позициями": "position_model.joblib",
    "Без позиций": "position_baseline_model.joblib",
}
FRAME = ["demo_sha256", "tick"]
ROUND = ["demo_sha256", "round"]
GROUPS = {
    "Новые тестовые матчи": "new_holdout",
    "Прежние тестовые матчи": "legacy_pilot",
    "Все тестовые матчи": None,
}


def stamp(path):
    info = path.stat()
    return str(path), info.st_mtime_ns, info.st_size


def dataset_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def model_directory(digest, root=ROOT):
    # Поздние версии проекта хранят модели этапа 32 в истории.
    root = Path(root)
    for folder in (project_file(root, "position_model_metrics.json").parent,
                   root / "data/history/position_32"):
        report = folder / "position_model_metrics.json"
        if report.exists():
            metadata = json.loads(report.read_text(encoding="utf-8"))
            if metadata.get("dataset_sha256") == digest:
                return folder
    raise ValueError("Не найдены метрики для SHA-256 выбранной таблицы состояний.")


def join_audit(states, players):
    """Внешнее соединение позволяет заметить пропуски с обеих сторон."""
    identity = [*FRAME, "steamid"]
    counts = players.groupby(FRAME, dropna=False).agg(
        rows=("steamid", "size"), unique_players=("steamid", "nunique"),
        first_round=("round", "min"), last_round=("round", "max"),
    )
    keys = states[[*FRAME, "round"]].drop_duplicates(FRAME)
    joined = keys.merge(counts, on=FRAME, how="outer", validate="one_to_one", indicator=True)
    both = joined["_merge"].eq("both")
    bad_count = joined["rows"].ne(10) | joined["unique_players"].ne(10)
    bad_round = joined["round"].ne(joined["first_round"]) | joined["round"].ne(joined["last_round"])
    return {
        "Повторные ключи состояний (лишние строки)": int(states.duplicated(FRAME).sum()),
        "Повторные записи игрока в кадре": int(players.duplicated(identity).sum()),
        "Строки состояний с пустым ключом или номером раунда": int(keys_with_nulls(states, [*FRAME, "round"])),
        "Строки игроков с пустым ключом или номером раунда": int(keys_with_nulls(players, [*identity, "round"])),
        "Кадры без записей игроков": int(joined["_merge"].eq("left_only").sum()),
        "Кадры игроков без состояния": int(joined["_merge"].eq("right_only").sum()),
        "Кадры с нарушением состава из десяти игроков": int((both & bad_count).sum()),
        "Кадры с несовпадающим номером раунда": int((both & bad_round).sum()),
    }


def keys_with_nulls(table, columns):
    return table[columns].isna().any(axis=1).sum()


def filter_states(states, split=None, match=None):
    if split is not None:
        states = states[states["split"].eq(split)]
    if match is not None:
        states = states[states["demo_sha256"].eq(match)]
    return states


def test_group(states, cohort):
    test = filter_states(states, split="test")
    return test if cohort is None else test[test["cohort"].eq(cohort)]


def players_for(states, players):
    return states[FRAME].merge(players, on=FRAME, how="inner", validate="one_to_many")


def ct_probability(states, bundle):
    model = bundle["model"]
    classes = list(model.classes_)
    if len(classes) != 2 or set(classes) != {0, 1}:
        raise ValueError("Модель должна содержать два класса: T (0) и CT (1).")
    if states.empty:
        return pd.Series(index=states.index, dtype=float, name="p_ct")
    # Порядок столбцов и номер класса берём из обученной модели.
    values = model.predict_proba(states.loc[:, bundle["features"]])[:, classes.index(1)]
    if not (np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all()):
        raise ValueError("Модель вернула недопустимую вероятность.")
    return pd.Series(values, index=states.index, name="p_ct")
