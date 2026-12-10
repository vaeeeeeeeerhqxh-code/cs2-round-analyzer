"""Compact read-only comparison of the frozen 70- and 100-demo releases."""

import math
import altair as alt
import pandas as pd
import streamlit as st

from equipment_replay import EventReplayUnavailable
from models_100_replay import load_registry100


FAMILIES = {"lr": "Логистическая регрессия", "hgb": "HGB", "mlp": "MLP"}
COHORTS = {"10 новых контрольных демо": "fresh10", "9 прежних контрольных демо": "control9",
           "5 прежних контрольных демо": "control5"}


def read_models100(root):
    """Use the replay release gate, then validate the older comparison columns too."""
    registry = load_registry100(root)
    report = registry["_release"]["comparison"]
    for cohort in COHORTS.values():
        count = report["counts"][cohort]
        for key in [f"{family}{size}" for family in FAMILIES for size in (70, 100)] + ["lr70_calibrated", "lr100_calibrated"]:
            score = report["cohorts"][cohort][key]
            if score["states"] != count["states"] or score["demos"] != count["demos"]:
                raise ValueError("Сравниваемые модели оценены на разных данных.")
            for metric in ("accuracy", "brier"):
                if not math.isfinite(score[metric]) or not 0 <= score[metric] <= 1:
                    raise ValueError("Недопустимая метрика сравнения.")
            matrix = score["confusion_matrix"]
            if len(matrix) != 2 or any(len(row) != 2 for row in matrix) or sum(map(sum, matrix)) != count["states"]:
                raise ValueError("Матрица ошибок не соответствует размеру проверки.")
    return registry


def comparison_rows(report, cohort):
    """Every row compares the same states, with no mixing of old/new OOF sets."""
    if cohort not in COHORTS.values():
        raise ValueError("Unknown comparison cohort")
    scores = report["cohorts"][cohort]
    return pd.DataFrame([{
        "Модель": label,
        "Accuracy 70, %": 100 * scores[family + "70"]["accuracy"],
        "Accuracy 100, %": 100 * scores[family + "100"]["accuracy"],
        "Изменение, п.п.": 100 * (scores[family + "100"]["accuracy"] - scores[family + "70"]["accuracy"]),
        "Brier 70 ↓": scores[family + "70"]["brier"],
        "Brier 100 ↓": scores[family + "100"]["brier"],
    } for family, label in FAMILIES.items()])


def comparison_chart_rows(report, cohort):
    return pd.DataFrame([{"Модель": label, "Версия": f"{size} демо", "Accuracy, %": 100 * report["cohorts"][cohort][f"{family}{size}"]["accuracy"]}
                         for family, label in FAMILIES.items() for size in (70, 100)])


def _scores_table(rows):
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        name: st.column_config.NumberColumn(format="%.4f" if "Brier" in name else "%.2f")
        for name in rows.columns if name != "Модель" and pd.api.types.is_numeric_dtype(rows[name])})


def render_models100_analysis(root):
    """Render only a verified completed release; never run inference from the UI."""
    try:
        registry = read_models100(root)
    except (EventReplayUnavailable, OSError, KeyError, TypeError, ValueError) as error:
        st.info("Сравнение на 100 демо появится после завершения обучения и проверки.")
        with st.expander("Состояние проверки"):
            st.caption(str(error))
        return
    report = registry["_release"]["comparison"]
    st.markdown("### Что изменилось после добавления данных")
    label = st.radio("Матчи для сравнения", list(COHORTS), horizontal=True, key="models100_cohort")
    cohort = COHORTS[label]
    count = report["counts"][cohort]
    st.caption(f"Обе версии проверены на одних и тех же {count['demos']} демо: "
               f"{count['rounds']:,} раундов, {count['states']:,} состояний. "
               "Обучающих демо: 56 → 76. Состав признаков и параметры моделей сохранены.")
    _scores_table(comparison_rows(report, cohort))
    chart = alt.Chart(comparison_chart_rows(report, cohort)).mark_bar().encode(
        x=alt.X("Модель:N", title=None, sort=list(FAMILIES.values()), axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Версия:N", sort=["70 демо", "100 демо"]),
        y=alt.Y("Accuracy, %:Q", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Версия:N", scale=alt.Scale(domain=["70 демо", "100 демо"], range=["#8294a9", "#55bfff"])),
        tooltip=["Модель:N", "Версия:N", alt.Tooltip("Accuracy, %:Q", format=".2f")])
    st.altair_chart(chart.properties(height=260), width="stretch")
    st.caption("Accuracy — доля правильных ответов по состояниям; Brier — ошибка вероятностей, меньше лучше. "
               "Состояния одного раунда связаны между собой. Оценка не гарантирует исход отдельного раунда.")
    if cohort == "fresh10":
        st.caption("Эти 10 демо были отложены до обучения. Все модели и правило выбора были зафиксированы "
                   "до первой оценки на них; по этому результату модели не перенастраивались.")
    else:
        st.caption("Этот контроль уже использовался в прошлых экспериментах. Он показывает сравнение версий, "
                   "но не является новой независимой проверкой.")

    with st.expander("Какие стороны модель путает"):
        family = st.selectbox("Модель для разбора", list(FAMILIES), format_func=FAMILIES.get, key="models100_confusion")
        for column, size in zip(st.columns(2), (70, 100)):
            score = report["cohorts"][cohort][f"{family}{size}"]
            with column:
                st.markdown(f"**Версия {size} демо**")
                st.dataframe(pd.DataFrame(score["confusion_matrix"], index=["Факт T", "Факт CT"],
                                          columns=["Прогноз T", "Прогноз CT"]), width="stretch")
                class_report = pd.DataFrame({name: score["classification_report"][name] for name in ("T", "CT")}).T
                st.dataframe(class_report, width="stretch", column_config={
                    name: st.column_config.NumberColumn(format="%d" if name == "support" else "%.3f") for name in class_report.columns})
        st.caption("Строка — фактический победитель, столбец — прогноз. Верные ответы находятся на диагонали. "
                   "Support — число состояний этого класса.")

    with st.expander("Как выбрали основную модель"):
        selected = FAMILIES[registry["models"][registry["default_model"]]["family"]]
        st.markdown(f"Основная модель: **{selected}**. Выбор сделан только по проверке внутри 76 обучающих демо.")
        rows = pd.DataFrame([{"Модель": FAMILIES[family], "OOF accuracy, %": 100 * score["accuracy"],
                              "Brier ↓": score["brier"], "Brier с весами раундов ↓": score["round_weighted_brier"]}
                             for family, score in report["oof100"].items()])
        _scores_table(rows)
        st.caption("Пять раз модель обучалась на части матчей и проверялась на остальных. Выбрана наибольшая "
                   "OOF accuracy; при равенстве — меньшая ошибка вероятностей с равным весом раундов. "
                   "OOF версий 70 и 100 содержит разные матчи: эти значения нельзя считать парным сравнением роста качества. "
                   "Параметры перенесены из прежних экспериментов без нового подбора; MLP обучена 4 эпохи.")

    with st.expander("Дополнительно: калибровка вероятностей LR"):
        rows = []
        for size in (70, 100):
            for suffix, variant in [("", "Исходная"), ("_calibrated", "Калиброванная")]:
                score = report["cohorts"][cohort][f"lr{size}{suffix}"]
                rows.append({"Модель": f"{variant} LR · {size} демо", "Accuracy, %": 100 * score["accuracy"], "Brier ↓": score["brier"]})
        _scores_table(pd.DataFrame(rows))
        accepted = "прошла" if report["calibration_accepted_100"] else "не прошла"
        st.caption(f"Калибровка версии 100 {accepted} заранее заданную проверку на обучающих матчах. "
                   "Это преобразование вероятностей той же LR, а не четвёртая основная модель. "
                   "Решение о её применении не зависит от выбранного здесь контроля.")


def render_models100_about(root):
    try:
        registry = read_models100(root)
    except (EventReplayUnavailable, OSError, KeyError, TypeError, ValueError):
        st.info("Версия на 100 демо ещё проходит подготовку и проверку.")
        return
    st.subheader("Анализ записанных матчей CS2")
    st.write("Помогает игроку или тренеру выбрать эпизоды для разбора: где изменилось преимущество, "
             "что происходило на карте и как менялась оценка победы.")
    counts = registry["cohorts"]
    columns = st.columns(3)
    columns[0].metric("Демо в датасете", "100")
    columns[1].metric("Для обучения", "76")
    columns[2].metric("Новых контрольных", "10")
    st.write("Прогноз победителя раунда CS2 на Mirage по состоянию игроков, экономике, снаряжению, зонам карты и C4. "
             "Три основные модели: логистическая регрессия, HGB и MLP; 136 признаков.")
    st.caption(f"Обучение: {counts['train']['rounds']:,} раундов, {counts['train']['states']:,} состояний. "
               "Контроль: прежние 9 + 5 демо и 10 новых. Версия на 70 демо и её результаты сохранены.")
    st.markdown("Источник новых записей: [Chimera CS2](https://huggingface.co/datasets/skkwowee/chimera-cs2), "
                "демки турнирных матчей с исходными ссылками HLTV. "
                "Проект предназначен для разбора записанного матча и анализа решений; оценка зависит от карты и представленных данных.")
    st.markdown("**Как пользоваться**\n\n"
                "1. В «Загрузить демку» выберите запись Mirage или укажите путь к ней.\n"
                "2. После обработки откройте «Разбор матча»: пять карточек ведут к нужному раунду и времени.\n"
                "3. В «Повторе матча» посмотрите позиции и изменение вероятности.\n"
                "4. Сохраните разбор в HTML, чтобы обсудить его без запуска приложения.\n"
                "5. В «Анализе модели» сравните версии на одинаковых контрольных матчах.")
    st.caption("Прогноз использует сведения наблюдателя об обеих сторонах и только прошлое относительно выбранного кадра. "
               "Стены и видимость не моделируются. Сдвиг рядом с событием не доказывает его причинного влияния "
               "и не является автоматической оценкой ошибки игрока. Перенос на другие карты и любительские матчи не проверен.")
    st.markdown("[Исходный код и инструкция](https://github.com/vaeeeeeeeerhqxh-code/cs2-round-analyzer)")
    st.caption("Авторы: Койшыман Нурдаулет и Мукашев Аядиль. Группа ВТ-24-А.")
