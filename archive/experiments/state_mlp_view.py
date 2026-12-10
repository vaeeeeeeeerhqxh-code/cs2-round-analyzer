"""Compare the standalone state MLP with the saved equipment models."""

import json

import pandas as pd
import streamlit as st

from equipment_replay import EQUIPMENT_MLP, equipment_folder, equipment_model_ready
from equipment_view import read_equipment_report


def read_state_mlp_report(root, stage=50):
    path = equipment_folder(root, stage) / "mlp/metrics.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def render_state_mlp_comparison(root):
    mlp = read_state_mlp_report(root)
    if mlp is None or not equipment_model_ready(root, EQUIPMENT_MLP):
        return
    st.subheader("Нейросеть MLP: сравнение на тех же состояниях")
    classic = read_equipment_report(root)
    gru = read_equipment_report(root, neural=True)
    sources = [("LR · позиции + экипировка", classic, "С позициями"),
               ("GRU · события + позиции + экипировка", gru, "События + позиции"),
               ("MLP · позиции + экипировка", mlp, "С позициями")]
    rows = []
    for label, report, variant in sources:
        if report is None:
            continue
        if (report.get("dataset_sha256") != mlp.get("dataset_sha256")
                or report.get("test_states") != mlp.get("test_states")
                or report.get("test_demos") != mlp.get("test_demos")):
            st.warning("Наборы проверки моделей различаются; сравнение MLP недоступно.")
            return
        score = report["models"][variant]
        rows.append({"Модель": label, "Accuracy, %": 100 * score["accuracy"],
                     "Brier ↓": score["brier"], "Log loss ↓": score.get("log_loss")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Accuracy, %": st.column_config.NumberColumn(format="%.2f"),
        "Brier ↓": st.column_config.NumberColumn(format="%.5f"),
        "Log loss ↓": st.column_config.NumberColumn(format="%.5f"),
    })
    st.caption(f"{mlp['test_demos']} тех же контрольных матчей, {mlp['test_states']:,} состояний. "
               "MLP и LR используют одни и те же 74 признака; GRU дополнительно получает события. "
               "Меньше Brier и log loss — лучше вероятности; выше accuracy — больше верных исходов.")
    st.write("MLP соединяет числовые признаки через полносвязные нейроны. "
             "Она оценивает один кадр и не хранит последовательность событий. "
             "Наличие нейросети само по себе не гарантирует улучшение результата.")
    with st.expander("Проверка MLP и ошибки классификации"):
        st.write(f"Выбранный вариант: {mlp.get('selected_candidate', mlp.get('algorithm', 'MLP'))}. "
                 "Архитектура и число эпох выбираются на обучающих матчах; "
                 "контрольные матчи используются для итоговой оценки.")
        score = mlp["models"]["С позициями"]
        if "confusion_matrix" in score:
            st.dataframe(pd.DataFrame(score["confusion_matrix"], index=["Факт T", "Факт CT"],
                                      columns=["Прогноз T", "Прогноз CT"]), width="stretch")
        if "classification_report" in score:
            report = score["classification_report"]
            if isinstance(report, dict):
                st.dataframe(pd.DataFrame({key: value for key, value in report.items()
                                           if isinstance(value, dict)}).T, width="stretch")
            else:
                st.text(report)
    image = equipment_folder(root) / "mlp/comparison.png"
    if image.is_file():
        st.download_button("Скачать сравнение MLP (PNG)", image.read_bytes(),
                           file_name="mlp_comparison.png", mime="image/png")
