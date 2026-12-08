"""Раздел Streamlit «Данные и ошибки»."""

import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from .data import (GROUPS, MODELS, PLAYERS, RADAR, ROUND, STATES, ct_probability,
                   dataset_digest, filter_states, join_audit, model_directory, players_for,
                   stamp, test_group)
from .maps import density_grid, density_image, frame_image
from .metrics import candidates, errors, evaluate, reliability


@st.cache_data(show_spinner="Читаем состояния и позиции игроков…")
def read_data(state_stamp, player_stamp):
    states = pd.read_parquet(state_stamp[0])
    players = pd.read_parquet(player_stamp[0])
    return states, players, join_audit(states, players), dataset_digest(Path(state_stamp[0]))


@st.cache_data(show_spinner="Считаем прогнозы на тестовых матчах…")
def predictions(state_stamp, model_stamp, digest, _states):
    bundle = joblib.load(model_stamp[0])
    if bundle["dataset_sha256"] != digest:
        raise ValueError("SHA-256 набора модели отличается от SHA-256 таблицы состояний.")
    test = test_group(_states, None)
    return ct_probability(test, bundle)


def totals(frame):
    matches, rounds, states = st.columns(3)
    matches.metric("Матчи", frame["demo_sha256"].nunique())
    rounds.metric("Раунды", len(frame.drop_duplicates(ROUND)))
    states.metric("Состояния", len(frame))


def choose_match(frame, key):
    matches = frame.drop_duplicates("demo_sha256").sort_values("demo_filename")
    names = matches["demo_filename"].copy()
    repeated = names.duplicated(keep=False)
    names.loc[repeated] += " · " + matches.loc[repeated, "demo_sha256"].str[:8]
    choices = {"Все матчи": None, **dict(zip(names, matches["demo_sha256"]))}
    return choices[st.selectbox("Матч", list(choices), key=key)]


def histogram(values, title, bins):
    counts, edges = np.histogram(values.dropna(), bins=bins)
    data = pd.DataFrame({"lo": edges[:-1], "hi": edges[1:], "n": counts})
    chart = alt.Chart(data).mark_bar(color="#55bfff").encode(
        x=alt.X("lo:Q", bin="binned", title=title), x2="hi:Q",
        y=alt.Y("n:Q", title="Состояния"),
        tooltip=[alt.Tooltip("lo:Q", title="От", format=".1f"),
                 alt.Tooltip("hi:Q", title="До", format=".1f"), alt.Tooltip("n:Q", title="Состояния")],
    ).properties(height=170)
    st.altair_chart(chart, width="stretch")


def overview(states, players, audit):
    a, b = st.columns(2)
    with a:
        selection = st.selectbox("Разделение", ["Все данные", "train", "test"], key="eda_split")
        split = None if selection == "Все данные" else selection
    subset = filter_states(states, split=split)
    with b:
        match = choose_match(subset, "eda_match")
    subset = filter_states(subset, match=match)
    if subset.empty:
        st.info("По выбранным фильтрам нет состояний.")
        return
    rounds = subset.drop_duplicates(ROUND)
    totals(subset)
    groups = subset.groupby(["split", "cohort"])
    summary = groups.agg(Матчи=("demo_sha256", "nunique"), Состояния=("tick", "size"))
    summary["Раунды"] = rounds.groupby(["split", "cohort"]).size()
    st.dataframe(summary.reset_index(), hide_index=True)
    with st.expander("Пропуски и проверка ключей"):
        st.caption("Проверка соединения охватывает обе полные таблицы. Ноль означает, что нарушение не найдено.")
        st.dataframe(pd.Series(audit, name="Количество").rename_axis("Проверка").reset_index(), hide_index=True)
        selected_players = players[players["demo_sha256"].isin(subset["demo_sha256"].unique())]
        if split is not None:
            selected_players = selected_players[selected_players["split"].eq(split)]
        missing = pd.concat([data.isna().sum().rename("Пропуски").rename_axis("Поле")
                             .reset_index().assign(Таблица=label)
                             for data, label in ((subset, "Состояния"), (selected_players, "Игроки"))],
                            ignore_index=True)
        st.caption("Пропуски в строках выбранного разделения и матча.")
        st.dataframe(missing[["Таблица", "Поле", "Пропуски"]], hide_index=True)

    st.subheader("Раунды по матчам")
    per_match = rounds.groupby(["demo_sha256", "demo_filename"]).size().rename("Раунды").reset_index()
    chart = alt.Chart(per_match).mark_bar().encode(
        x=alt.X("Раунды:Q"), y=alt.Y("demo_filename:N", sort="-x", title="Матч",
                                       axis=alt.Axis(labelLimit=320)),
        tooltip=["demo_filename:N", "Раунды:Q"],
    ).properties(height=max(80, len(per_match) * 21))
    st.altair_chart(chart, width="stretch")
    wins = rounds["ct_win"].value_counts().reindex([0, 1], fill_value=0)
    st.subheader("Победители уникальных раундов")
    win_table = pd.DataFrame({"Сторона": ["T", "CT"], "Победы": wins.to_numpy(),
                              "Доля": (wins / len(rounds)).map("{:.1%}".format).to_numpy()})
    st.dataframe(win_table, hide_index=True)
    st.caption("Каждый раунд учитывается один раз независимо от его длительности.")
    st.subheader("Распределения по состояниям")
    st.caption("Одно наблюдение — один сохранённый кадр. В длинных раундах кадров больше.")
    histogram(subset["elapsed"], "Секунды с начала активной фазы", 18)
    alive = (subset["ct_alive"] + subset["t_alive"]).value_counts().reindex(range(11), fill_value=0)
    st.bar_chart(alive.rename_axis("Живых игроков обеих сторон").rename("Состояния").reset_index(),
                 x="Живых игроков обеих сторон", y="Состояния", height=180)
    histogram(subset["ct_equipment"] + subset["t_equipment"], "Экипировка живых игроков обеих сторон, $", 18)

    st.subheader("Где находились живые игроки")
    if any(audit.values()):
        st.warning("Карта недоступна до исправления ошибок соединения. См. проверку ключей.")
        return
    points = players_for(subset, players)
    grids = {side: density_grid(points, side) for side in ("CT", "T")}
    maximum = max(grid.max() for grid in grids.values())
    st.caption(f"Яркость показывает число записанных позиций в ячейке. Для обеих сторон одна "
               f"логарифмическая шкала от 0 до {int(maximum)}. Каждая запись — один живой игрок в кадре. "
               "Исход раунда в расчёт плотности не входит.")
    with Image.open(RADAR) as radar:
        for column, (side, grid) in zip(st.columns(2), grids.items()):
            column.image(density_image(radar, grid, side, maximum), width="stretch",
                         caption=f"{side} · {int(grid.sum()):,} позиций")


def quality(frame, report, group):
    totals(frame)
    result = evaluate(frame)
    if result is None:
        st.info("В этой тестовой группе нет состояний.")
        return
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{result['accuracy']:.2%}")
    b.metric("Brier по состояниям", f"{result['brier']:.5f}")
    c.metric("Brier с равным весом раундов", f"{result['round_brier']:.5f}")
    st.caption("Первый Brier усредняет квадрат ошибки по кадрам. Второй сначала усредняет его внутри раунда. Меньше — лучше.")
    st.dataframe(result["classes"], hide_index=True)
    if frame["ct_win"].nunique() < 2 or result["classes"].isna().any().any():
        st.info("Для класса без фактических побед или прогнозов часть показателей не определена. Такие ячейки пусты.")
    st.subheader("Матрица ошибок")
    st.caption("Строки — фактический победитель, столбцы — прогноз. CT выбирается при p(CT) ≥ 0,5.")
    matrix = pd.DataFrame(result["matrix"], index=["Факт T", "Факт CT"], columns=["Прогноз T", "Прогноз CT"])
    st.dataframe(matrix)
    st.subheader("Насколько надёжны вероятности")
    table = reliability(frame)
    axis = alt.Scale(domain=[0, 1], nice=False)
    baseline = alt.Chart(pd.DataFrame({"v": [0, 1]})).mark_line(strokeDash=[4, 4], color="#afb8c5").encode(
        x=alt.X("v:Q", title="Средний прогноз CT", scale=axis, axis=alt.Axis(format="%")),
        y=alt.Y("v:Q", title="Доля фактических побед CT", scale=axis, axis=alt.Axis(format="%")))
    curve = alt.Chart(table[table["count"].gt(0)]).mark_line(point=True, color="#55bfff").encode(
        x="mean_p:Q", y="observed:Q", order="mean_p:Q",
        tooltip=[alt.Tooltip("interval:N", title="Интервал"), alt.Tooltip("count:Q", title="Состояния"),
                 alt.Tooltip("mean_p:Q", title="Средний прогноз", format=".1%"),
                 alt.Tooltip("observed:Q", title="Победы CT", format=".1%")])
    st.altair_chart((baseline + curve).properties(height=310), width="stretch")
    st.caption("На диагонали прогноз совпадает с долей побед CT. Точка ниже диагонали означает завышенную оценку шанса CT.")
    st.dataframe(table.rename(columns={"interval": "Интервал", "count": "Состояния",
                                       "mean_p": "Средний прогноз CT", "observed": "Доля побед CT"})
                 [["Интервал", "Состояния", "Средний прогноз CT", "Доля побед CT"]], hide_index=True)
    st.subheader("Сравнение алгоритмов")
    st.caption(f"{group} · агрегированные результаты обучения из JSON. Для леса и бустинга сохранены только метрики.")
    st.dataframe(candidates(report, GROUPS[group]), hide_index=True)


def show_errors(frame, players, audit):
    match = choose_match(frame, "error_match")
    subset = filter_states(frame, match=match)
    if subset.empty:
        st.info("Для выбранного матча и группы нет тестовых состояний.")
        return
    one = st.checkbox("Одна самая уверенная ошибка на раунд", value=True)
    cases = errors(subset, one)
    if cases.empty:
        st.success("В выбранных состояниях модель правильно предсказала все исходы.")
        return
    sides = {0: "T", 1: "CT"}
    st.caption(f"Случаев в списке: {len(cases)}. Сначала идут самые уверенные ошибочные прогнозы.")
    options = {f"{r.demo_filename} · раунд {r['round']} · {r.elapsed:.1f} с · tick {r.tick} · "
               f"{sides[r.prediction]} {r.confidence:.1%}": idx for idx, r in cases.iterrows()}
    index = options[st.selectbox("Ошибочный кадр", list(options), key="error_frame")]
    row = cases.loc[index]
    st.write(f"Модель оценила шанс CT в {row.p_ct:.1%}, шанс T — в {1-row.p_ct:.1%}. "
             f"Прогноз — {sides[row.prediction]}, раунд выиграли {sides[row.ct_win]}. "
             f"В кадре живы {int(row.ct_alive)} CT и {int(row.t_alive)} T.")
    st.caption(f"{row.demo_filename} · раунд {int(row['round'])} · {row.elapsed:.1f} с · tick {int(row.tick)} "
               f"· бомба {'установлена' if row.bomb_planted else 'не установлена'}")
    state = pd.DataFrame([{"Сторона": side, "Живы": int(row[f"{side.lower()}_alive"]),
                           "Суммарное HP": int(row[f"{side.lower()}_hp"]),
                           "Экипировка живых, $": int(row[f"{side.lower()}_equipment"])} for side in ("CT", "T")])
    st.dataframe(state, hide_index=True)
    if any(audit.values()):
        st.warning("Для карты требуется корректное соединение кадров и игроков. См. обзор данных.")
        return
    points = players_for(cases.loc[[index]], players).sort_values(["side", "steamid"]).reset_index(drop=True)
    left, right = st.columns([1.3, 1])
    with Image.open(RADAR) as radar:
        left.image(frame_image(radar, points), width="stretch",
                   caption="CT — синие, T — оранжевые. Круг — живой игрок, тёмный квадрат — погибший.")
    right.dataframe(pd.DataFrame({"№": points.index + 1, "Игрок": points["name"], "Сторона": points["side"],
                                  "HP": points["hp"], "Состояние": np.where(points["hp"] > 0, "Жив", "Погиб")}),
                    hide_index=True)
    st.caption("Показаны сохранённые позиции выбранного кадра. По одному кадру нельзя установить причину поражения.")


def render():
    st.title("Данные и ошибки")
    st.caption("Исторический этап: 32 матча Mirage. Здесь сравниваются сохранённые модели с позициями "
               "и без позиций на одинаковых матчах. Итоговые три модели на 100 демках показаны "
               "в разделе «Анализ модели»; это разные эксперименты и проверочные группы.")
    section = st.radio("Что посмотреть", ["Обзор данных", "Качество прогнозов", "Разбор ошибок"],
                       horizontal=True, key="analytics_section")
    try:
        state_stamp = stamp(STATES)
        states, players, audit, digest = read_data(state_stamp, stamp(PLAYERS))
        if section == "Обзор данных":
            overview(states, players, audit)
            return
        group_col, model_col = st.columns(2)
        group = group_col.selectbox("Проверочная группа", list(GROUPS), key="analytics_group")
        model = model_col.selectbox("Модель", list(MODELS), key="analytics_model")
        model_dir = model_directory(digest)
        frame = test_group(states, GROUPS[group]).copy()
        frame["p_ct"] = predictions(state_stamp, stamp(model_dir / MODELS[model]), digest, states)
        if section == "Качество прогнозов":
            report = json.loads((model_dir / "position_model_metrics.json").read_text(encoding="utf-8"))
            quality(frame, report, group)
        else:
            show_errors(frame, players, audit)
    except (OSError, KeyError, ValueError) as exc:
        st.error(f"Не удалось показать раздел. Проверьте файлы позиционного набора. Подробности: {exc}")
