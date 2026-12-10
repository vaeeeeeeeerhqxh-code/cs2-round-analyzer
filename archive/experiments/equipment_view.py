"""Before/after equipment comparison on the exact same control states."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from equipment_replay import equipment_folder


def read_equipment_report(root, neural=False, stage=50):
    path = equipment_folder(root, stage) / ("event_gru/metrics.json" if neural else "classic/position_model_metrics.json")
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data(show_spinner=False)
def _same_test(old_path, new_path, old_updated, new_updated):
    columns = ["demo_sha256", "round", "tick", "ct_win", "split"]
    old = pd.read_parquet(old_path, columns=columns)
    new = pd.read_parquet(new_path, columns=columns)
    order = ["demo_sha256", "tick"]
    old = old.loc[old.split.eq("test")].sort_values(order).reset_index(drop=True)
    new = new.loc[new.split.eq("test")].sort_values(order).reset_index(drop=True)
    return old.equals(new), len(old), int(old.demo_sha256.nunique())


def render_equipment_comparison(root):
    root = Path(root)
    classic = read_equipment_report(root)
    neural = read_equipment_report(root, neural=True)
    if classic is None and neural is None:
        return
    st.subheader("Оружие, броня и гранаты: сравнение до и после")
    previous_path = root / "data/position_dataset_50/position_states.parquet"
    current_path = equipment_folder(root) / "position_states.parquet"
    if not current_path.is_file():
        st.info("Расширенная таблица ещё готовится.")
        return
    matches, states, demos = _same_test(str(previous_path), str(current_path),
                                       previous_path.stat().st_mtime_ns, current_path.stat().st_mtime_ns)
    if not matches:
        st.warning("Контрольные состояния различаются; сравнение до/после недоступно.")
        return
    old_classic = json.loads((root / "position_model_metrics.json").read_text(encoding="utf-8"))
    old_neural_path = root / "data/position_dataset_50/event_gru/metrics.json"
    old_neural = json.loads(old_neural_path.read_text(encoding="utf-8")) if old_neural_path.exists() else None
    rows = []
    sources = [("До добавления", old_classic), ("До добавления", old_neural),
               ("С экипировкой", classic), ("С экипировкой", neural)]
    for stage, report in sources:
        if report is None:
            continue
        for variant, result in report["models"].items():
            rows.append({"Этап": stage, "Признаки": variant, "Алгоритм": result["algorithm"],
                         "Accuracy, %": 100 * result["accuracy"], "Brier ↓": result["brier"],
                         "Log loss ↓": result.get("log_loss")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Accuracy, %": st.column_config.NumberColumn(format="%.2f"),
        "Brier ↓": st.column_config.NumberColumn(format="%.5f"),
        "Log loss ↓": st.column_config.NumberColumn(format="%.5f"),
    })
    st.caption(f"Точно те же {demos} контрольных демок и {states:,} состояний, те же исходы и ticks. "
               "Изменились признаки; прежние модели и результаты сохранены.")
    st.caption("В исходном наборе на 271 демке оружие, броня и гранаты уже были. "
               "В нашем прежнем варианте на 50 демках без позиций оставалось девять базовых признаков. "
               "Здесь сведения об экипировке извлечены для тех же 50 демок; оценка исходного набора 271 не смешивается с этой проверкой.")
    with st.expander("Как проверяли расширенные модели"):
        st.write("Для обучения используются 41 демка. Пять проверок разделяют целые матчи; "
                 "число эпох GRU и выбор обычного алгоритма определяются на обучающей части. "
                 "Девять контрольных матчей уже использовались для наблюдения за проектом.")
        if classic is not None:
            candidates = []
            for variant, result in classic["models"].items():
                for algorithm, scores in result.get("candidate_test_metrics", {}).items():
                    candidates.append({"Признаки": variant, "Алгоритм": algorithm,
                                       "Brier валидации ↓": result["validation_brier"][algorithm],
                                       "Accuracy тест": scores["accuracy"], "Brier тест ↓": scores["brier"],
                                       "Выбран": algorithm == result["algorithm"]})
            if candidates:
                st.dataframe(pd.DataFrame(candidates), hide_index=True, width="stretch")
        if neural is not None:
            score = neural["models"]["События + позиции"]
            st.markdown("**GRU с экипировкой: confusion matrix**")
            st.dataframe(pd.DataFrame(score["confusion_matrix"], index=["Факт T", "Факт CT"],
                                      columns=["Прогноз T", "Прогноз CT"]), width="stretch")
            context = neural.get("context", {})
            if "test" in context:
                st.caption(f"Контекст: {context['max_events']} событий; обрезанных контрольных префиксов: "
                           f"{context['test']['truncated_states']}.")
    image = equipment_folder(root) / "comparison.png"
    if image.exists():
        st.download_button("Скачать сравнение с экипировкой (PNG)", image.read_bytes(),
                           file_name="equipment_comparison.png", mime="image/png")
