"""Controlled comparison of saved 50- and 70-demo equipment models."""

import json

import altair as alt
import pandas as pd
import streamlit as st

from equipment_replay import equipment_dataset_folder, equipment_folder
from equipment_view import _same_test, read_equipment_report
from state_mlp_view import read_state_mlp_report


def render_stage_comparison(root):
    reports = {stage: [read_equipment_report(root, stage=stage),
                       read_equipment_report(root, neural=True, stage=stage),
                       read_state_mlp_report(root, stage=stage)] for stage in (50, 70)}
    if not any(reports[70]):
        return
    st.subheader("Расширение 50 → 70 демо: один и тот же тест")
    if not all(report is not None for stage in reports.values() for report in stage):
        st.info("Сравнение появится после готовности всех трёх семейств моделей нового этапа.")
        return
    paths = [equipment_folder(root, stage) / "position_states.parquet" for stage in (50, 70)]
    if not all(path.is_file() for path in paths):
        st.info("Таблицы для проверки общего теста ещё готовятся.")
        return
    same, states, demos = _same_test(str(paths[0]), str(paths[1]),
                                     paths[0].stat().st_mtime_ns, paths[1].stat().st_mtime_ns)
    if not same:
        st.warning("Тестовые ticks или исходы различаются; прямое сравнение этапов недоступно.")
        return
    rows = []
    variants = [("Обычная модель", "С позициями"), ("GRU", "События + позиции"), ("MLP", "С позициями")]
    for stage, family_reports in reports.items():
        reference = family_reports[0]
        for (family, variant), report in zip(variants, family_reports):
            if (report.get("dataset_sha256") != reference.get("dataset_sha256")
                    or report.get("test_states") != states or report.get("test_demos") != demos):
                st.warning("Оценки семейств относятся к разным наборам; сравнение этапов недоступно.")
                return
            score = report["models"][variant]
            rows.append({"Этап данных": f"{stage} демо", "Семейство": family,
                         "Алгоритм": score["algorithm"], "Обучающих демок": report["train_demos"],
                         "Accuracy, %": 100 * score["accuracy"], "Brier ↓": score["brier"],
                         "Log loss ↓": score.get("log_loss")})
    frame = pd.DataFrame(rows)
    colors = alt.Scale(domain=["50 демо", "70 демо"], range=["#8395ab", "#55bfff"])
    left, right = st.columns(2)
    for column, metric, title in [(left, "Accuracy, %", "Accuracy: больше — лучше"),
                                   (right, "Brier ↓", "Brier: меньше — лучше")]:
        scale = alt.Scale(domain=[0, 100]) if metric == "Accuracy, %" else alt.Scale(zero=True)
        chart = alt.Chart(frame).mark_bar().encode(
            x=alt.X("Семейство:N", sort=[v[0] for v in variants], title=None),
            xOffset=alt.XOffset("Этап данных:N", sort=["50 демо", "70 демо"]),
            y=alt.Y(f"{metric}:Q", title=metric, scale=scale),
            color=alt.Color("Этап данных:N", scale=colors, title=None),
            tooltip=["Этап данных", "Семейство", "Алгоритм", "Обучающих демок",
                     alt.Tooltip("Accuracy, %:Q", format=".2f"), alt.Tooltip("Brier ↓:Q", format=".5f")],
        ).properties(height=300, title=title)
        with column:
            st.altair_chart(chart, width="stretch")
    st.dataframe(frame, hide_index=True, width="stretch", column_config={
        "Accuracy, %": st.column_config.NumberColumn(format="%.2f"),
        "Brier ↓": st.column_config.NumberColumn(format="%.5f"),
        "Log loss ↓": st.column_config.NumberColumn(format="%.5f"),
    })
    deltas = []
    for family, _ in variants:
        pair = frame.loc[frame["Семейство"].eq(family)].set_index("Этап данных")
        before, after = pair.loc["50 демо"], pair.loc["70 демо"]
        deltas.append({"Семейство": family,
                       "Δ Accuracy, п.п.": after["Accuracy, %"] - before["Accuracy, %"],
                       "Δ Brier": after["Brier ↓"] - before["Brier ↓"]})
    st.dataframe(pd.DataFrame(deltas), hide_index=True, width="stretch", column_config={
        "Δ Accuracy, п.п.": st.column_config.NumberColumn(format="%+.2f"),
        "Δ Brier": st.column_config.NumberColumn(format="%+.5f"),
    })
    registry = json.loads((equipment_dataset_folder(root, 70) / "position_demos.json").read_text(encoding="utf-8"))
    reserved = sum(item.get("split") == "holdout" for item in registry)
    st.caption(f"Проверены точно те же {demos} контрольных матчей и {states:,} состояний: "
               "совпали SHA демок, номера раундов, ticks и правильные исходы. "
               f"Новые {reserved} holdout-матчей в эти оценки не входят.")
    st.caption("В обеих версиях те же 74 числовых признака позиций и снаряжения; GRU также получает события. "
               "Переобучение и выбор параметров выполнены на обучающей части. "
               "Общий тест уже использовался при развитии проекта; свежая проверка оценивается отдельно. "
               "Для Δ Brier отрицательное значение означает улучшение.")


def render_fresh_holdout(root):
    """Display the saved final evaluation; never run holdout predictions here."""
    path = equipment_folder(root, 70) / "holdout_evaluation.json"
    if not path.is_file():
        return
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        st.info("Отчёт свежей проверки пока недоступен.")
        return
    required = {f"{stage}/{family}" for stage in (50, 70) for family in ("classic", "gru", "mlp")}
    if (set(report.get("models", {})) != required or not report.get("frozen_artifacts")
            or report.get("holdout_used_for_selection") is not False
            or report.get("test_used_for_selection") is not False):
        st.warning("Отчёт свежей проверки не содержит полного подтверждения зафиксированных моделей.")
        return
    st.subheader(f"Архив 50 → 70: первая проверка на {report['holdout_demos']} добавленных матчах")
    st.caption("На этапе 50 → 70 этот набор впервые использовался для итоговой оценки. "
               "После этого его результаты стали известны; для новых тактических моделей это повторный мониторинг. "
               "Этот набор отличается от прежних 9 контрольных матчей на графиках выше. "
               "Архитектуры, параметры, число эпох, масштабирование и словари всех шести моделей "
               "зафиксированы до этой проверки. Здесь показан сохранённый отчёт; "
               "страница не запускает новые прогнозы на свежих матчах.")
    a, b, c = st.columns(3)
    a.metric("Свежих матчей", report["holdout_demos"])
    b.metric("Свежих раундов", report["holdout_rounds"])
    c.metric("Свежих состояний", f"{report['holdout_states']:,}")
    families = {"classic": "Обычная модель", "gru": "GRU", "mlp": "MLP"}
    rows = []
    for family, label in families.items():
        for stage in (50, 70):
            score = report["models"][f"{stage}/{family}"]
            rows.append({"Этап модели": f"{stage} демо", "Семейство": label,
                         "Алгоритм": score["algorithm"], "Accuracy, %": 100 * score["accuracy"],
                         "Brier ↓": score["brier"],
                         "Accuracy по раундам, %": 100 * score["round_weighted_accuracy"],
                         "Brier по раундам ↓": score["round_weighted_brier"],
                         "Log loss ↓": score.get("log_loss")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Accuracy, %": st.column_config.NumberColumn(format="%.2f"),
        "Brier ↓": st.column_config.NumberColumn(format="%.5f"),
        "Accuracy по раундам, %": st.column_config.NumberColumn(format="%.2f"),
        "Brier по раундам ↓": st.column_config.NumberColumn(format="%.5f"),
        "Log loss ↓": st.column_config.NumberColumn(format="%.5f"),
    })
    deltas = [{"Свежая проверка · семейство": families[family],
               "Δ Accuracy, п.п.": scores["accuracy_change_pp"],
               "Δ Brier": scores["brier_change"],
               "Δ Brier по раундам": report["models"][f"70/{family}"]["round_weighted_brier"] -
                                      report["models"][f"50/{family}"]["round_weighted_brier"]}
              for family, scores in report.get("comparison", {}).items()]
    if deltas:
        st.dataframe(pd.DataFrame(deltas), hide_index=True, width="stretch", column_config={
            "Δ Accuracy, п.п.": st.column_config.NumberColumn(format="%+.2f"),
            "Δ Brier": st.column_config.NumberColumn(format="%+.5f"),
            "Δ Brier по раундам": st.column_config.NumberColumn(format="%+.5f"),
        })
    st.caption("Все шесть моделей оценены на одинаковых новых состояниях. "
               "Дельты означают результат модели этапа 70 минус результат модели этапа 50. "
               "Это отдельный эксперимент: его значения не объединяются с прежним тестом. "
               "Пять матчей дают ограниченную оценку; после просмотра результатов этот набор "
               "тоже становится наблюдаемым тестом.")
    st.caption("Обычные метрики дают каждому состоянию одинаковый вес. В метриках «по раундам» "
               "каждый раунд получает одинаковый суммарный вес, независимо от его длины.")
    before, after = report["models"]["50/mlp"], report["models"]["70/mlp"]
    if after["brier"] < before["brier"] and after["round_weighted_brier"] > before["round_weighted_brier"]:
        st.info("Эффект расширения смешанный: у MLP обычный Brier улучшился, "
                f"но Brier по раундам вырос с {before['round_weighted_brier']:.5f} "
                f"до {after['round_weighted_brier']:.5f}. Все показатели нужно рассматривать вместе.")
    with st.expander("Как модели были зафиксированы перед свежей проверкой"):
        st.write(f"Сохранены SHA-256 для {len(report['frozen_artifacts'])} файлов моделей, "
                 "масштабирования, словарей и протоколов. Эти файлы не изменялись во время проверки.")
        st.dataframe(pd.DataFrame([{"Файл": name, "SHA-256 перед проверкой": sha}
                                   for name, sha in report["frozen_artifacts"].items()]),
                     hide_index=True, width="stretch")
        st.caption(f"Дата проверки: {report.get('evaluated_utc', '—')}. "
                   f"SHA набора состояний: {report.get('holdout_snapshot_keys_sha256', '—')}.")
