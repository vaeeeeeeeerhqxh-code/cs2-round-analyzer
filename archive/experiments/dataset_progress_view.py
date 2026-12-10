"""История сохранённых результатов и сравнение объёмов на общем тесте."""

import json
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


def _stage_colors(count):
    start, end = (126, 145, 169), (85, 191, 255)
    return [
        "#" + "".join(f"{round(a + (b - a) * index / max(1, count - 1)):02x}"
                       for a, b in zip(start, end))
        for index in range(count)
    ]


def _comparison_chart(data, labels, field, title, maximum, number_format,
                      text_field=None, multiline_labels=False, horizontal=False):
    axis = alt.Axis(title=None, labelAngle=0, labelLimit=220)
    if multiline_labels:
        axis = alt.Axis(title=None, labelAngle=0, labelLimit=240,
                        labelExpr="split(datum.label, '\\n')", labelLineHeight=16)
    score_tooltip = (alt.Tooltip(field=text_field, type="nominal", title=field)
                     if text_field else alt.Tooltip(f"{field}:Q", format=number_format))
    if horizontal:
        base = alt.Chart(data).encode(
            y=alt.Y("Этап:N", sort=labels, axis=alt.Axis(title=None, labelLimit=190,
                         labelExpr="split(datum.label, '\\n')", labelLineHeight=14)),
            x=alt.X(f"{field}:Q", title=title, scale=alt.Scale(domain=[0, maximum], zero=True)),
            color=alt.Color("Этап:N", legend=None, scale=alt.Scale(domain=labels, range=_stage_colors(len(labels)))),
            tooltip=[alt.Tooltip("Запуск:N"), alt.Tooltip("Обучающих демок:Q", format="d"), score_tooltip])
        bars = base.mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, size=19)
        values = base.mark_text(dx=5, align="left", color="#eaf0f7", fontSize=12).encode(
            text=alt.Text(field=text_field, type="nominal") if text_field else alt.Text(f"{field}:Q", format=number_format))
        return (bars + values).properties(height=max(300, 42 * len(labels)), background="#172335").configure_view(
            strokeOpacity=0).configure_axis(labelColor="#c3cedd", titleColor="#eaf0f7",
                                            domainColor="#42536b", gridColor="#2b3c53", gridOpacity=.5)
    base = alt.Chart(data).encode(
        x=alt.X("Этап:N", sort=labels,
                axis=axis),
        y=alt.Y(f"{field}:Q", title=title,
                scale=alt.Scale(domain=[0, maximum], zero=True)),
        color=alt.Color("Этап:N", legend=None,
                        scale=alt.Scale(domain=labels, range=_stage_colors(len(labels)))),
        tooltip=[alt.Tooltip("Этап:N"), alt.Tooltip("Обучающих демок:Q", format="d"),
                 score_tooltip],
    )
    bars = base.mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=58)
    values = base.mark_text(dy=-9, color="#eaf0f7", fontSize=13).encode(
        text=(alt.Text(field=text_field, type="nominal") if text_field
              else alt.Text(f"{field}:Q", format=number_format)))
    return (bars + values).properties(height=270, background="#172335").configure_view(
        strokeOpacity=0).configure_axis(
            labelColor="#c3cedd", titleColor="#eaf0f7", domainColor="#42536b",
            gridColor="#2b3c53", gridOpacity=0.5,
        )


def _render_controlled_progress(folder):
    """Показать пересчитанные этапы на одном проверочном наборе."""
    path = Path(folder) / "dataset_progress.json"
    if not path.exists():
        return
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        st.caption("Сравнение расширения датасета обновляется.")
        return
    stages = report.get("stages", [])
    if report.get("schema_version") != 1 or len(stages) < 2:
        return

    protocol = report["protocol"]
    benchmark = protocol["benchmark"]
    first, last = stages[0], stages[-1]
    labels = [stage["label"] for stage in stages]
    data = pd.DataFrame([{
        "Этап": stage["label"],
        "Демок в датасете": stage["dataset_demos"],
        "Обучающих демок": stage["train_demos"],
        "Обучающих раундов": stage["train_rounds"],
        "Обучающих состояний": stage["train_states"],
        "Accuracy, %": 100 * stage["metrics"]["accuracy"],
        "Brier": stage["metrics"]["brier"],
    } for stage in stages])

    st.subheader("Как расширение данных изменило прогноз")
    total_col, train_col = st.columns(2)
    with total_col, st.container(border=True):
        st.metric("Демок в датасете", f"{first['dataset_demos']} → {last['dataset_demos']}")
        st.caption("Общий объём вместе с проверочными матчами.")
    with train_col, st.container(border=True):
        st.metric("Демок для обучения", f"{first['train_demos']} → {last['train_demos']}")
        st.caption("Эти матчи действительно участвовали в обучении.")

    st.caption(
        f"Все этапы заново проверены на одном тесте: {benchmark['demos']} матчей, "
        f"{benchmark['rounds']} раундов и {benchmark['states']:,} состояний. "
        f"Ретроспективное сравнение: {protocol['algorithm']}, "
        f"одни и те же {len(protocol['features'])} признака и одинаковая подготовка данных."
    )

    accuracy_col, brier_col = st.columns(2)
    with accuracy_col:
        st.markdown("**Accuracy на одинаковом тесте**")
        st.altair_chart(_comparison_chart(
            data, labels, "Accuracy, %", "Верных прогнозов, %", 100, ".2f"
        ), width="stretch")
        difference = 100 * (last["metrics"]["accuracy"] - first["metrics"]["accuracy"])
        st.metric("Accuracy последнего этапа", f"{last['metrics']['accuracy']:.2%}",
                  delta=f"{difference:+.2f} п.п.")
    with brier_col:
        st.markdown("**Brier: меньше — точнее вероятности**")
        maximum = max(0.05, math.ceil(float(data["Brier"].max()) * 1.25 * 100) / 100)
        st.altair_chart(_comparison_chart(
            data, labels, "Brier", "Ошибка вероятностей Brier", maximum, ".4f"
        ), width="stretch")
        difference = last["metrics"]["brier"] - first["metrics"]["brier"]
        st.metric("Brier последнего этапа", f"{last['metrics']['brier']:.4f}",
                  delta=f"{difference:+.4f}", delta_color="inverse")
    st.caption("Изменения указаны относительно первого этапа. У accuracy лучше больше, у Brier — меньше.")

    st.dataframe(data, hide_index=True, width="stretch", column_config={
        "Accuracy, %": st.column_config.NumberColumn(format="%.2f"),
        "Brier": st.column_config.NumberColumn(format="%.4f"),
    })
    with st.expander("Условия сравнения"):
        st.write("**Обучение:** каждому раунду дан одинаковый суммарный вес, "
                 "чтобы длинные раунды с большим числом кадров не перевешивали короткие.")
        st.write("**Алгоритм и подготовка:** для всех этапов применена одна "
                 "конфигурация модели и текущая обработка признаков. "
                 "Проверочные матчи в обучение не входят.")
        st.write("**Оценка:** обычная accuracy по состояниям и обычный Brier. "
                 "Соседние состояния одного раунда связаны между собой.")
        st.write("**Признаки:** время раунда, бомба, число живых игроков, здоровье, "
                 "экипировка и расположение команд.")
        st.write("Шесть общих проверочных матчей не входили в первоначальный набор из восьми. "
                 "Старый этап пересчитан на текущей подготовке данных для сопоставимости.")
    image = Path(folder) / "dataset_progress.png"
    if image.exists():
        st.download_button("Скачать сравнение (PNG)", data=image.read_bytes(),
                           file_name="dataset_progress.png", mime="image/png")


def _render_history(folder, runs):
    first, last = runs[0], runs[-1]
    rows = []
    for index, run in enumerate(runs, start=1):
        accuracy = f"{100 * run['accuracy']:.{run['accuracy_digits']}f}%"
        brier = f"{run['brier']:.{run['brier_digits']}f}"
        rows.append({
            "Этап": f"{'GRU' if 'GRU' in run['algorithm'] else 'MLP' if 'MLP' in run['algorithm'] else 'Этап'} {index}: {run['dataset_demos']} демо\n"
                    + ("Зоны + C4\n" if run.get("feature_set") == "tactical" else
                       "Снаряжение\n" if run.get("feature_set") == "equipment" else "")
                    + f"Контроль: {run['test_demos']}"
                    + ((f"\nДоп. контроль: {run['holdout_demos']}" if run.get("holdout_reused") else
                        f"\nНовый тест: {run['holdout_demos']}") if run.get("holdout_demos") else ""),
            "Запуск": run["label"],
            "Демок в датасете": run["dataset_demos"],
            "Обучающих демок": run["train_demos"],
            "Контрольных демок": run["test_demos"],
            "Доп. контрольных демок": run.get("holdout_demos", 0),
            "Accuracy, %": 100 * run["accuracy"], "Brier": run["brier"],
            "accuracy_label": accuracy, "brier_label": brier,
        })
        if len(runs) > 13:
            name = "Deep Sets" if "Deep Sets" in run["algorithm"] else "HGB" if "HistGradientBoosting" in run["algorithm"] else "GRU" if "GRU" in run["algorithm"] else "MLP" if "MLP" in run["algorithm"] else "LR"
            variant = "Данные каждого игрока" if run.get("feature_set") == "deep_sets" else "Тюнинг · зоны + C4" if run.get("tuning") else "Зоны + C4" if run.get("feature_set") == "tactical" else "Снаряжение" if run.get("feature_set") == "equipment" else "Исходные признаки"
            rows[-1]["Этап"] = f"{index}. {name} · {run['dataset_demos']} демо\n{variant}"
    data = pd.DataFrame(rows)
    labels = data["Этап"].tolist()

    st.subheader("История результатов проекта")
    for column, title, field in zip(st.columns(3),
                                     ("Демок в датасете", "Демок для обучения", "Контрольных демок"),
                                     ("dataset_demos", "train_demos", "test_demos")):
        with column, st.container(border=True):
            st.metric(title, f"{first[field]} → {last[field]}")

    original_accuracy = f"{100 * first['accuracy']:.{first['accuracy_digits']}f}%"
    st.caption(
        f"Первое значение {original_accuracy} взято из сохранённого результата первого пилота. "
        "Тестовые наборы и подготовка данных в этих запусках отличаются. "
        "Для сопоставления на общем тесте открой блок ниже."
    )
    accuracy_col, brier_col = st.columns(2)
    with accuracy_col:
        st.markdown("**Accuracy по запускам**")
        st.altair_chart(_comparison_chart(
            data, labels, "Accuracy, %", "Верных прогнозов, %", 100, ".2f",
            text_field="accuracy_label", multiline_labels=True, horizontal=len(runs) > 13,
        ), width="stretch")
    with brier_col:
        st.markdown("**Brier по запускам: меньше — лучше**")
        maximum = max(0.05, math.ceil(float(data["Brier"].max()) * 1.25 * 100) / 100)
        st.altair_chart(_comparison_chart(
            data, labels, "Brier", "Ошибка вероятностей Brier", maximum, ".4f",
            text_field="brier_label", multiline_labels=True, horizontal=len(runs) > 13,
        ), width="stretch")

    table = data[["Запуск", "Демок в датасете", "Обучающих демок", "Контрольных демок",
                  "Доп. контрольных демок", "accuracy_label", "brier_label"]].rename(
                      columns={"accuracy_label": "Accuracy", "brier_label": "Brier"})
    st.dataframe(table, hide_index=True, width="stretch")
    with st.expander("Подробности запусков"):
        st.dataframe(pd.DataFrame([{
            "Запуск": run["label"], "Алгоритм": run["algorithm"],
            "Признаки": "Данные каждого игрока + 136 признаков" if run.get("feature_set") == "deep_sets" else "Зоны и C4 · тюнинг" if run.get("tuning") else "Зоны и C4" if run.get("feature_set") == "tactical" else
                       "Со снаряжением" if run.get("feature_set") == "equipment" else "Исходные",
            "Обучающих состояний": run["train_states"],
            "Тестовых состояний": run["test_states"],
            "Источник результата": run["source_file"],
            "Версия": run.get("source_commit", "Текущая версия"),
        } for run in runs]), hide_index=True, width="stretch")
    image = Path(folder) / "experiment_history.png"
    if image.exists():
        st.download_button("Скачать историю результатов (PNG)", data=image.read_bytes(),
                           file_name="experiment_history.png", mime="image/png")


def render_dataset_progress(folder):
    """Показать реальные запуски, затем отдельное сравнение на общем тесте."""
    path = Path(folder) / "experiment_history.json"
    try:
        history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, json.JSONDecodeError):
        history = {}
    runs = history.get("runs", [])
    if history.get("schema_version") != 1 or len(runs) < 2:
        _render_controlled_progress(folder)
        return
    _render_history(folder, runs)
    if (Path(folder) / "dataset_progress.json").exists():
        with st.expander("Сравнение на одинаковых 6 матчах", expanded=False):
            _render_controlled_progress(folder)
