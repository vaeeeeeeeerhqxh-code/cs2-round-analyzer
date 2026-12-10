"""Сравнение событийной нейросети с сохранёнными обычными моделями."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from event_replay import VARIANT, artifact_folder


def read_gru_report(root, model_dir=None):
    path = (Path(model_dir) if model_dir is not None else artifact_folder(root)) / "metrics.json"
    if not path.exists():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return report if VARIANT in report.get("models", {}) else None


def render_event_gru_comparison(root):
    root = Path(root)
    report = read_gru_report(root)
    if report is None:
        return
    baseline = json.loads((root / "position_model_metrics.json").read_text(encoding="utf-8"))
    st.subheader("События + позиции: эксперимент с GRU")
    if (report.get("dataset_sha256") != baseline.get("dataset_sha256")
            or any(report.get(key) != baseline.get(key) for key in ("train_demos", "test_demos", "test_states"))):
        st.warning("Набор проверки GRU отличается от обычных моделей. Прямое сравнение временно недоступно.")
        return
    scores = report["models"][VARIANT]
    rows = []
    for name, result in [*(baseline["models"].items()), (VARIANT, scores)]:
        rows.append({"Модель": name, "Алгоритм": result["algorithm"],
                     "Accuracy, %": 100 * result["accuracy"], "Brier ↓": result["brier"],
                     "Log loss ↓": result.get("log_loss")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Accuracy, %": st.column_config.NumberColumn(format="%.2f"),
        "Brier ↓": st.column_config.NumberColumn(format="%.5f"),
        "Log loss ↓": st.column_config.NumberColumn(format="%.5f"),
    })
    st.caption(f"Одинаковые {report['test_demos']} контрольных матчей и {report['test_states']:,} состояний; "
               f"для обучения использована {report['train_demos']} демка. Старые модели сохранены. "
               "Эта проверка уже использовалась при развитии проекта.")
    tokenizer_path = artifact_folder(root) / "tokenizer.json"
    config = None
    if tokenizer_path.exists():
        config = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        limit = config.get("max_events")
        if limit:
            st.info(f"Контекст GRU — до {limit} последних событий раунда. "
                    "Каждый прогноз использует только уже произошедшие события и текущее состояние игроков.")
    context = report.get("context", {})
    if "train" in context and "test" in context:
        train_context, test_context = context["train"], context["test"]
        st.caption(f"Самый длинный вход: {train_context['max']} событий при обучении и "
                   f"{test_context['max']} при проверке. Обрезанных контрольных префиксов: "
                   f"{test_context['truncated_states']} из {test_context['states']}.")
    if config is not None:
        with st.expander("Словарь токенов"):
            vocabulary = sorted(config["event_types"].items(), key=lambda item: item[1])
            st.dataframe(pd.DataFrame([{"Код": int(code), "Тип события": name}
                                       for name, code in vocabulary]), hide_index=True, width="stretch")
            st.caption("Один токен — одно событие. Тип получает код из сохранённого словаря; "
                       "участники, оружие, координаты и время передаются отдельными полями.")
    cohort = scores.get("test_cohorts", {}).get("new_holdout")
    if cohort:
        st.caption(f"На шести общих контрольных матчах: accuracy {cohort['accuracy']:.2%}, "
                   f"Brier {cohort['brier']:.5f}.")
    with st.expander("Ошибки и условия проверки GRU"):
        matrix = scores.get("confusion_matrix")
        if matrix:
            st.markdown("**Confusion matrix: строки — фактический исход, столбцы — прогноз.**")
            st.dataframe(pd.DataFrame(matrix, index=["Факт T", "Факт CT"],
                                      columns=["Прогноз T", "Прогноз CT"]), width="stretch")
        classification = scores.get("classification_report", {})
        if classification:
            st.dataframe(pd.DataFrame({key: value for key, value in classification.items()
                                       if isinstance(value, dict)}).T, width="stretch")
        st.write("Словарь и масштабирование обучаются только на обучающих матчах. "
                 "Валидация разделяет целые демки; соседние состояния одного раунда не считаются независимыми. "
                 "Выбор числа эпох не использует контрольные матчи.")
    image = artifact_folder(root) / "comparison.png"
    if image.exists():
        st.download_button("Скачать сравнение GRU (PNG)", data=image.read_bytes(),
                           file_name="event_gru_comparison.png", mime="image/png")


def render_event_round_log(root, source_sha256, round_number, model_dir=None, dataset_dir=None):
    dataset = Path(dataset_dir) if dataset_dir is not None else Path(root) / "data/position_dataset_50"
    path = dataset / "events/events.parquet"
    events = pd.read_parquet(path, filters=[("demo_sha256", "==", source_sha256),
                                           ("round", "==", int(round_number))])
    def actor(slot):
        slot = int(slot)
        return "—" if slot == 0 else f"CT{slot}" if slot <= 5 else f"T{slot - 5}"
    with st.expander(f"Журнал событий раунда · {len(events)} токенов"):
        display = events[["elapsed", "event_type", "actor_slot", "target_slot", "weapon", "damage"]].copy()
        config = json.loads(((Path(model_dir) if model_dir is not None else artifact_folder(root)) / "tokenizer.json").read_text(encoding="utf-8"))
        display.insert(1, "Код токена", display.event_type.map(config["event_types"]).fillna(
            config["event_types"]["UNK"]).astype(int))
        display["actor_slot"] = display.actor_slot.map(actor)
        display["target_slot"] = display.target_slot.map(actor)
        st.dataframe(display.rename(columns={"elapsed": "Время, с", "event_type": "Событие",
                                             "actor_slot": "Игрок", "target_slot": "Цель",
                                             "weapon": "Оружие", "damage": "Урон"}), hide_index=True,
                     width="stretch")
        st.caption("Здесь можно просмотреть полный журнал. При прогнозе на конкретном кадре "
                   "модель получает только префикс до этого кадра.")
