"""Read-only display of train-only hyperparameter selection and saved monitoring."""

import json

import altair as alt
import pandas as pd
import streamlit as st

from equipment_replay import EQUIPMENT_POSITION, EQUIPMENT_GRU, EQUIPMENT_MLP
from tactical_view import tactical_folder, read_tactical_report, _row


FAMILIES = [("LR", "classic", EQUIPMENT_POSITION, "С позициями"),
            ("GRU", "gru", EQUIPMENT_GRU, "События + позиции"),
            ("MLP", "mlp", EQUIPMENT_MLP, "С позициями")]
BEFORE, AFTER = "Прежние параметры", "Подбор по OOF accuracy"


def _training_caption(report):
    training = report.get("training", {})
    details = []
    if training.get("final_epochs") is not None:
        details.append(f"Финальное обучение: {training['final_epochs']} эпох")
    if training.get("parameters") is not None:
        details.append(f"обучаемых параметров: {training['parameters']:,}")
    if details:
        st.caption("; ".join(details) + ".")


def render_tuned_parameters(report):
    st.caption("Основной критерий настройки — accuracy на OOF-прогнозах обучающих матчей: "
               "каждый такой прогноз получен моделью, которая не обучалась на этом матче. "
               "При равной accuracy учитывается Brier с равным весом раундов. "
               "Порог класса остаётся 0.5. Brier также сохранён для оценки вероятностей.")
    with st.expander("Выбранные гиперпараметры · " + str(report.get("selected_candidate", "выбранный вариант"))):
        params = report.get("selected_parameters", {})
        if params:
            st.dataframe(pd.DataFrame([{"Параметр": name, "Выбранное значение": json.dumps(value, ensure_ascii=False)}
                                       for name, value in params.items()]), hide_index=True, width="stretch")
        else:
            st.info("Параметры выбранного варианта пока не записаны в отчёт.")
        _training_caption(report)


def _render_table(rows, column):
    frame = pd.DataFrame(rows)
    st.dataframe(frame, hide_index=True, width="stretch", column_config={
        "Accuracy, %": st.column_config.NumberColumn(format="%.2f"),
        "Brier ↓": st.column_config.NumberColumn(format="%.5f"),
        "Accuracy по раундам, %": st.column_config.NumberColumn(format="%.2f"),
        "Brier по раундам ↓": st.column_config.NumberColumn(format="%.5f"),
        "Log loss ↓": st.column_config.NumberColumn(format="%.5f"),
    })
    rows = []
    for family, *_ in FAMILIES:
        pair = frame.loc[frame["Семейство"].eq(family)].set_index(column)
        before, after = pair.loc[BEFORE], pair.loc[AFTER]
        rows.append({"Настройка · семейство": family,
                     "Δ Accuracy, п.п.": after["Accuracy, %"] - before["Accuracy, %"],
                     "Δ Brier": after["Brier ↓"] - before["Brier ↓"],
                     "Δ Brier по раундам": after["Brier по раундам ↓"] - before["Brier по раундам ↓"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Δ Accuracy, п.п.": st.column_config.NumberColumn(format="%+.2f"),
        "Δ Brier": st.column_config.NumberColumn(format="%+.5f"),
        "Δ Brier по раундам": st.column_config.NumberColumn(format="%+.5f"),
    })
    return frame


def render_tuning_comparison(root):
    tuned = [read_tactical_report(root, kind, tuned=True) for _, _, kind, _ in FAMILIES]
    if not any(tuned):
        return
    st.subheader("Настройка гиперпараметров: LR, GRU и MLP")
    if not all(tuned):
        st.info("Итог появится после фиксации всех трёх моделей и сохранения оценок.")
        return
    baseline = [read_tactical_report(root, kind) for _, _, kind, _ in FAMILIES]
    if not all(baseline):
        st.info("Предыдущие тактические модели недоступны для сравнения.")
        return
    reference = baseline[0]
    for report in baseline + tuned:
        if (report.get("dataset_sha256") != reference.get("dataset_sha256")
                or report.get("zones_sha256") != reference.get("zones_sha256")
                or any(report.get(key) != reference.get(key) for key in ("test_states", "test_demos", "train_demos"))):
            st.warning("Данные, разметка или состав проверки различаются; сравнение настроек недоступно.")
            return
    st.caption("Те же 70 демо и 136 признаков зон, C4, позиций и экипировки. "
               "На предыдущем этапе нейросети выбирались по Brier. Здесь изменены параметры моделей "
               "и критерий выбора: основной показатель — OOF accuracy с равным весом состояний; "
               "при равенстве учитывается Brier с равным весом раундов. Порог 0.5 фиксирован. "
               "Новый критерий применяется также к выбору лучшей эпохи нейросетей. "
               "Вся настройка выполнена только на обучающих матчах; оба мониторинговых набора уже использовались раньше.")
    st.markdown(f"**Прежний мониторинг: {reference['test_demos']} матчей, {reference['test_states']:,} состояний**")
    rows = []
    column = "Настройка · мониторинг 9"
    for label, reports in ((BEFORE, baseline), (AFTER, tuned)):
        for (family, _, _, variant), report in zip(FAMILIES, reports):
            rows.append(_row(label, family, report["models"][variant], column))
    frame = _render_table(rows, column)
    left, right = st.columns(2)
    for panel, metric, title in ((left, "Accuracy, %", "Accuracy: больше — лучше"),
                                (right, "Brier ↓", "Brier: меньше — лучше")):
        scale = alt.Scale(domain=[0, 100]) if metric == "Accuracy, %" else alt.Scale(zero=True)
        chart = alt.Chart(frame).mark_bar().encode(
            x=alt.X("Семейство:N", sort=[family for family, *_ in FAMILIES], title=None),
            xOffset=alt.XOffset(f"{column}:N", sort=[BEFORE, AFTER]),
            y=alt.Y(f"{metric}:Q", scale=scale),
            color=alt.Color(f"{column}:N", title=None,
                            scale=alt.Scale(domain=[BEFORE, AFTER], range=["#8395ab", "#65dca8"])),
            tooltip=["Семейство", column, alt.Tooltip("Accuracy, %:Q", format=".2f"),
                     alt.Tooltip("Brier ↓:Q", format=".5f")],
        ).properties(height=280, title=title)
        with panel:
            st.altair_chart(chart, width="stretch")
    _render_reused_five(root)
    st.caption("Изменение accuracy и Brier может иметь разные направления. "
               "Brier по раундам даёт каждому раунду одинаковый суммарный вес; обычный Brier — каждому состоянию. "
               "В дельтах отрицательный Brier означает улучшение. Подбор параметров не гарантирует улучшение на каждом наборе.")
    with st.expander("Какие параметры выбраны на обучающих матчах"):
        for (family, _, _, _), report in zip(FAMILIES, tuned):
            st.markdown(f"**{family}: {report.get('selected_candidate', 'выбранный вариант')}**")
            params = report.get("selected_parameters", {})
            st.dataframe(pd.DataFrame([{"Гиперпараметр": name, "Значение": json.dumps(value, ensure_ascii=False)}
                                       for name, value in params.items()]), hide_index=True, width="stretch")
            _training_caption(report)
            candidates = []
            for name, result in report.get("validation_candidates", {}).items():
                if "accuracy" in result and "round_weighted_brier" in result:
                    candidates.append({"Кандидат": name, "OOF accuracy, %": 100 * result["accuracy"],
                                       "OOF Brier ↓": result.get("brier"),
                                       "OOF Brier по раундам ↓": result["round_weighted_brier"],
                                       "Выбран": name == report.get("selected_candidate")})
            if candidates:
                st.dataframe(pd.DataFrame(candidates), hide_index=True, width="stretch", column_config={
                    "OOF accuracy, %": st.column_config.NumberColumn(format="%.2f"),
                    "OOF Brier ↓": st.column_config.NumberColumn(format="%.5f"),
                    "OOF Brier по раундам ↓": st.column_config.NumberColumn(format="%.5f"),
                })
    image = tactical_folder(root, tuned=True) / "comparison.png"
    if image.is_file():
        st.download_button("Скачать сравнение настройки (PNG)", image.read_bytes(),
                           file_name="tactical_tuning_comparison.png", mime="image/png")


def _render_reused_five(root):
    path = tactical_folder(root, tuned=True) / "monitoring_evaluation.json"
    if not path.is_file():
        return
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        st.info("Отчёт повторного мониторинга настройки пока недоступен.")
        return
    expected = {f"{experiment}/{family}" for experiment in ("baseline", "tuned") for family in ("classic", "gru", "mlp")}
    if (set(report.get("models", {})) != expected or report.get("previously_evaluated") is not True
            or report.get("fresh_holdout") is not False
            or report.get("baseline_predictions_reused") is not True
            or report.get("monitoring_used_for_selection") is not False):
        st.warning("Не подтверждён состав повторно используемого мониторинга настройки.")
        return
    st.markdown(f"**Повторно используемый мониторинг настройки: {report['monitoring_demos']} матчей, "
                f"{report['monitoring_rounds']} раундов, {report['monitoring_states']:,} состояний**")
    st.caption("Эти 5 матчей уже оценивались на предыдущих этапах. Это повторно используемый мониторинг, "
               "а не новый holdout. Страница читает сохранённые результаты; прежние модели не прогнозируются заново.")
    rows = []
    for experiment, label in (("baseline", BEFORE), ("tuned", AFTER)):
        for family, key, _, _ in FAMILIES:
            rows.append(_row(label, family, report["models"][f"{experiment}/{key}"], "Настройка · повторный мониторинг 5"))
    _render_table(rows, "Настройка · повторный мониторинг 5")
