"""Compact UI and replay adapter for the frozen 70-demo LR calibration study."""

import json
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from probability_calibration import SigmoidMapper


COHORTS = {"OOF: обучающие матчи": "oof", "9 контрольных демо": "control9", "5 контрольных демо": "control5"}
VARIANTS = {"baseline": "Исходная LR", "calibrated": "LR с калибровкой"}
MODEL_NAME = "LR с калибровкой · 70 демо"


def calibration_folder(root):
    return Path(root) / "data/position_dataset_70/calibration"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_calibration(root):
    """Return the frozen comparison, or None if the experiment is not installed."""
    directory = calibration_folder(root)
    if not (directory / "comparison.json").is_file():
        return None
    result = _read(directory / "comparison.json")
    plan = _read(directory / "plan.json")
    verification = _read(directory / "verification.json")
    selection = _read(directory / "selection.json")
    expected = {"dataset_demos": 70, "train_demos": 56, "test_demos": 9, "holdout_demos": 5,
                "train_states": 22808, "test_states": 3948, "holdout_states": 2334}
    if any(plan["counts"].get(key) != value for key, value in expected.items()):
        raise ValueError("Калибровка относится к сохранённому разбиению 56/9/5, а не к новому датасету.")
    if not verification.get("passed") or plan.get("monitoring_used_for_selection") is not False:
        raise ValueError("Проверка калибровки не завершена или нарушено разделение данных.")
    if result["selected_for_use"] != selection["selected_for_use"]:
        raise ValueError("Сохранённые результаты и решение по OOF не совпадают.")
    for key, states in [("oof", 22808), ("control9", 3948), ("control5", 2334)]:
        for variant in VARIANTS:
            score = result[key][variant]
            if score["states"] != states:
                raise ValueError("В сравнении изменилось число состояний.")
            for metric in ("accuracy", "brier", "round_weighted_brier", "log_loss"):
                value = score[metric]
                if not math.isfinite(value) or value < 0 or (metric != "log_loss" and value > 1):
                    raise ValueError("Недопустимое значение метрики калибровки.")
            bins = score["calibration_bins"]
            if sum(item["states"] for item in bins) != states:
                raise ValueError("Группы вероятностей не покрывают весь проверочный набор.")
            if any(not 0 <= item[field] <= 1 for item in bins for field in ("mean_probability", "observed_frequency")):
                raise ValueError("Недопустимая точка кривой калибровки.")
    return {**result, "counts": plan["counts"], "verification": verification}


def calibration_revision(root):
    """Cache revision for comparison, fitted mapper and decision."""
    directory = calibration_folder(root)
    names = ["comparison.json", "mapper.json", "selection.json", "verification.json", "plan.json"]
    if not all((directory / name).is_file() for name in names):
        return ()
    return tuple((name, (directory / name).stat().st_mtime_ns, (directory / name).stat().st_size) for name in names)


def replay_calibration(root):
    """Return (probability mapper, replay metrics), only for an accepted candidate."""
    report = read_calibration(root)
    if report is None:
        raise FileNotFoundError("Сохранённая калибровка LR не найдена.")
    if not report["selected_for_use"]:
        raise ValueError("Калибровка не прошла заранее заданное правило выбора по обучающим матчам.")
    mapper = SigmoidMapper(**_read(calibration_folder(root) / "mapper.json"))
    if not math.isfinite(mapper.slope) or not math.isfinite(mapper.intercept) or mapper.slope < 0:
        raise ValueError("Недопустимые коэффициенты калибровки.")
    score = report["control9"]["calibrated"]
    metrics = {"algorithm": "Логистическая регрессия с калибровкой", "model_name": MODEL_NAME,
               "test_accuracy": score["accuracy"], "test_brier": score["brier"],
               "train_matches": 56, "test_matches": 9, "dataset_demos": 70, "calibrated": True}
    return mapper, metrics


def calibration_rows(report):
    return pd.DataFrame([{"Проверка": label, "Вариант": name,
                          "Accuracy, %": 100 * report[key][variant]["accuracy"],
                          "Brier ↓": report[key][variant]["brier"]}
                         for label, key in COHORTS.items() for variant, name in VARIANTS.items()])


def calibration_curve_rows(report, cohort):
    if cohort not in COHORTS.values():
        raise ValueError("Unknown calibration cohort")
    return pd.DataFrame([{"Вариант": name, "Оценка модели": row["mean_probability"],
                          "Фактическая доля CT": row["observed_frequency"], "Состояний": row["states"]}
                         for variant, name in VARIANTS.items() for row in report[cohort][variant]["calibration_bins"]])


def render_calibration_analysis(root):
    """Root app places this compact section in its own expander."""
    st.markdown("**Насколько процент на экране соответствует результатам?**")
    try:
        report = read_calibration(root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.warning(f"Не удалось открыть проверку вероятностей: {error}")
        return
    if report is None:
        st.info("Эксперимент калибровки пока не подготовлен.")
        return
    st.caption("Версия на 70 демо: 56 обучающих, 9 и 5 контрольных. Та же LR и 136 признаков; "
               "дополнительно настроены два коэффициента преобразования вероятности.")
    st.dataframe(calibration_rows(report), hide_index=True, width="stretch", column_config={
        "Accuracy, %": st.column_config.NumberColumn(format="%.2f"),
        "Brier ↓": st.column_config.NumberColumn(format="%.6f")})
    st.caption("Accuracy — правильные ответы; Brier — ошибка вероятностей, меньше лучше. "
               "Улучшение вероятностей небольшое и не означает роста всех показателей.")
    label = st.radio("Данные для кривой вероятностей", list(COHORTS), index=1, horizontal=True,
                     key="calibration_curve_cohort")
    rows = calibration_curve_rows(report, COHORTS[label])
    curves = alt.Chart(rows).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("Оценка модели:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("Фактическая доля CT:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("Вариант:N", scale=alt.Scale(domain=list(VARIANTS.values()), range=["#8595aa", "#55bfff"])),
        tooltip=["Вариант", alt.Tooltip("Оценка модели:Q", format=".1%"),
                 alt.Tooltip("Фактическая доля CT:Q", format=".1%"), "Состояний:Q"])
    diagonal = alt.Chart(pd.DataFrame({"x": [0., 1.], "y": [0., 1.]})).mark_line(
        color="#bcc7d5", strokeDash=[5, 5]).encode(x="x:Q", y="y:Q")
    st.altair_chart((diagonal + curves).properties(height=280), width="stretch")
    st.caption("Пунктир — совпадение оценки с наблюдаемой долей побед CT. Каждая точка объединяет состояния "
               "с близкими вероятностями; это не независимые матчи. Ближе к диагонали — лучше соответствие.")
    if report["selected_for_use"]:
        st.markdown("Калибровка прошла заранее заданную проверку на обучающих матчах; "
                    "Brier улучшился в пяти внешних частях. Общая accuracy практически не изменилась.")
    else:
        st.markdown("Калибровка не прошла правило выбора. Исходная LR сохранена основной; кандидат доступен для исследования.")
    st.caption("Это сохранённый эксперимент на 70 демо. Коэффициенты проверялись на вложенных разбиениях по демкам. "
               "Параметры LR ранее выбирались по OOF; контроли 9/5 тоже уже просматривались. "
               "Независимая проверка переноса относится к отдельному сравнению на новых контрольных демках. "
               "Здесь не заявляется достижение 80% accuracy или гарантия исхода.")
