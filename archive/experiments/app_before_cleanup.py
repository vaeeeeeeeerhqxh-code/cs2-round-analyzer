"""Повтор матчей и компактное сравнение сохранённых моделей CS2."""

import base64
from collections import Counter
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from predict_replay import predict_replay
from event_gru_view import read_gru_report, render_event_round_log
from event_replay import (GRU_MODEL_KEY, EventReplayUnavailable, artifact_folder,
                          artifact_revision, artifacts_ready, predict_event_match,
                          replay_model_metrics, source_metadata)
from equipment_replay import (EQUIPMENT_BASE, EQUIPMENT_POSITION, EQUIPMENT_GRU, EQUIPMENT_MLP,
                              EQUIPMENT_BASE_70, EQUIPMENT_POSITION_70, EQUIPMENT_GRU_70, EQUIPMENT_MLP_70,
                              TACTICAL_POSITION_70, TACTICAL_GRU_70, TACTICAL_MLP_70, TACTICAL_KEYS,
                              TUNED_POSITION_70, TUNED_GRU_70, TUNED_MLP_70, TUNED_KEYS,
                              HGB_POSITION_70, HGB_REGULARIZED_70, HGB_KEYS,
                              EQUIPMENT_KEYS, equipment_model_path, equipment_model_ready,
                              equipment_revision, predict_equipment_match, equipment_stage, equipment_kind,
                              equipment_dataset_folder, equipment_source_metadata, reserved_holdout_source)
from equipment_view import read_equipment_report
from state_mlp_view import read_state_mlp_report
from tactical_view import read_tactical_report, add_tactical_overlay
from tuning_view import render_tuned_parameters
from compact_analysis_view import read_hgb_report, render_compact_analysis
from defense_view import (REPLAY_LABELS, DEFENSE_MODELS, read_defense_results,
                          render_defense_analysis, render_about)
from demo_import import imported_package_ready, reserved_import_source
from demo_import_view import render_demo_import
from match_review import build_match_review
from match_review_view import render_match_review
from calibration_view import (calibration_revision, read_calibration, replay_calibration,
                              render_calibration_analysis)
from models_100_replay import (MODEL_KEYS as MODELS100_KEYS, available_models100,
                               predict100, load_registry100)
from models_100_view import render_models100_analysis, render_models100_about


folder = Path(__file__).resolve().parent
models100 = available_models100(folder)
st.set_page_config(page_title="CS2 Round Analyzer", page_icon="🎯", layout="wide")
st.markdown("""
<style>
    .stApp {background: #101722; color: #eaf0f7;}
    .block-container {max-width: 1200px; padding-top: 2rem;}
    .hero {padding: 1.2rem 1.5rem; border: 1px solid #2b3c53;
           border-radius: 18px; background: #172335; margin-bottom: 1.5rem;}
    .hero h1 {margin: 0 0 .25rem; font-size: 2rem;}
    .hero p {margin: 0; color: #aebcd0;}
</style>
""", unsafe_allow_html=True)

replay_root = folder / "data" / "local_replays"
sample_root = folder / "data" / "sample_replay"
full_sample_root = folder / "data" / "sample_full_match"
replay_sources = []
for source in [sample_root, full_sample_root, replay_root, *sorted(replay_root.glob("*/"))]:
    if (source / "radar.png").exists() and ((source / "index.json").exists()
                                           or (source / "replay.json").exists()):
        if source == sample_root:
            label = "Демонстрационный раунд · Aurora — Spirit"
        elif source == full_sample_root:
            label = "Готовый полный матч · MOUZ — FaZe · 20 раундов"
        elif source == replay_root:
            label = "Исходная локальная демка"
        else:
            label = source.name
        index_path = source / "index.json"
        source_index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
        if (reserved_holdout_source(folder, source_index.get("source_demo"), source_index.get("source_sha256"))
                or reserved_import_source(folder, source_index.get('source_demo'), source_index.get('source_sha256'))):
            continue
        if source not in (sample_root, full_sample_root, replay_root) and index_path.exists():
            label = source_index.get("source_demo", label)
        replay_sources.append((label, source))


@st.cache_data(show_spinner="Считаем прогнозы по раундам...")
def load_match(replay_dir, index_updated, model_updated, model_file, event_revision=(),
               calibrated=False, mapper_revision=()):
    replay_folder = Path(replay_dir)
    index_file = replay_folder / "index.json"
    index = json.loads(index_file.read_text(encoding="utf-8"))
    bundle = None if model_file == GRU_MODEL_KEY or model_file in EQUIPMENT_KEYS or model_file in MODELS100_KEYS else joblib.load(folder / model_file)
    replays = {}
    for item in index["rounds"]:
        replay = json.loads((replay_folder / item["file"]).read_text(encoding="utf-8"))
        replays[item["round"]] = replay if bundle is None else predict_replay(replay, bundle)
        if bundle is not None:
            replays[item["round"]]["model_metrics"] = bundle["metrics"]
    if model_file in MODELS100_KEYS:
        replays = predict100(folder, index, replays, model_file, replay_dir=replay_folder, calibrated=calibrated)
    elif model_file == GRU_MODEL_KEY:
        replays = predict_event_match(folder, index, replays,
                                     load_event_predictor(str(artifact_folder(folder)), event_revision))
        metrics = replay_model_metrics(read_gru_report(folder))
        for replay in replays.values():
            replay["model_metrics"] = metrics
    elif model_file in EQUIPMENT_KEYS:
        predictor = (load_event_predictor(str(equipment_model_path(folder, model_file).parent), event_revision)
                     if equipment_kind(model_file) == EQUIPMENT_GRU else
                     load_state_predictor(str(equipment_model_path(folder, model_file).parent), event_revision)
                     if equipment_kind(model_file) == EQUIPMENT_MLP else None)
        mapper, metrics_override = replay_calibration(folder) if calibrated else (None, None)
        if calibrated and model_file != TUNED_POSITION_70:
            raise ValueError('Эта калибровка относится только к выбранной LR на 70 демо.')
        replays = predict_equipment_match(folder, index, replays, model_file,
                                         replay_dir=replay_folder, predictor=predictor,
                                         probability_mapper=mapper, metrics_override=metrics_override)
    return index, replays


@st.cache_resource(show_spinner="Загружаем GRU...")
def load_event_predictor(model_dir, revision):
    # Обычные модели работают и без TensorFlow.
    from event_gru_predictor import EventGRUPredictor
    return EventGRUPredictor(model_dir).load()


@st.cache_resource(show_spinner="Загружаем MLP...")
def load_state_predictor(model_dir, revision):
    from state_mlp import StateMLPPredictor
    return StateMLPPredictor(model_dir).load()


def read_regularized_model_report(root):
    path = equipment_model_path(root, HGB_REGULARIZED_70).parent / "position_model_metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


st.title("CS2 Round Analyzer")
st.caption("Вероятность победы и ключевые моменты записанного раунда")
if 'navigate_to' in st.session_state:
    st.session_state['main_view'] = st.session_state.pop('navigate_to')
view = st.segmented_control("Раздел", ["Повтор матча", "Разбор матча", "Загрузить демку", "Анализ модели", "Данные и ошибки", "О проекте"],
                            default="Повтор матча", key='main_view')
if view == 'Данные и ошибки':
    from analytics.page import render

    render()
    st.stop()
if view == 'Загрузить демку':
    render_demo_import(folder)
    st.stop()
if view == "О проекте":
    if models100:
        render_models100_about(folder)
    else:
        render_about(folder)
    st.stop()

if replay_sources:
    if view in {"Повтор матча", "Разбор матча"}:
        # File names are display labels; two different imports can share one.
        source_ids = [str(source.resolve()) for _, source in replay_sources]
        label_counts = Counter(label for label, _ in replay_sources)
        label_numbers = Counter()
        display_labels = {}
        for (label, _), source_id in zip(replay_sources, source_ids):
            label_numbers[label] += 1
            display_labels[source_id] = (f"{label} · запись {label_numbers[label]}"
                                         if label_counts[label] > 1 else label)
        requested_source = st.session_state.pop('open_imported_match', None)
        requested_id = str(Path(requested_source).resolve()) if requested_source else None
        if requested_id in source_ids:
            st.session_state['replay_match_choice'] = requested_id
        elif st.session_state.get('replay_match_choice') not in source_ids:
            # Migrate pre-update sessions only when the old label is unambiguous.
            old_label = st.session_state.get('replay_match_choice')
            matches = [source_id for (label, _), source_id in zip(replay_sources, source_ids)
                       if label == old_label]
            st.session_state['replay_match_choice'] = matches[0] if len(matches) == 1 else source_ids[0]
        selected_match = st.selectbox("Матч для повтора", source_ids, format_func=display_labels.get,
                                      index=0, key='replay_match_choice')
        replay_folder = Path(selected_match)
        if replay_folder == full_sample_root:
            st.caption("Готовый пример полного разбора. Этот матч входил в обучение; качество моделей оценивается на отдельных матчах в разделе «Анализ модели».")
        index_file = replay_folder / "index.json"
        choices = {"Исходная модель · 271 демка": "replay_model.joblib"}
        if (folder / "position_model.joblib").exists() and (
                folder / "position_baseline_model.joblib").exists():
            position_metrics = json.loads((folder / "position_model_metrics.json").read_text(encoding="utf-8"))
            total_demos = position_metrics["train_demos"] + position_metrics["test_demos"]
            choices = {f"С позициями · {total_demos} демо": "position_model.joblib",
                       f"Без позиций · {total_demos} демо": "position_baseline_model.joblib",
                       **choices}
        if artifacts_ready(folder) and index_file.exists():
            replay_index = json.loads(index_file.read_text(encoding="utf-8"))
            try:
                source_metadata(folder, replay_index.get("source_demo"), replay_index.get("source_sha256"))
            except EventReplayUnavailable:
                if st.session_state.get('replay_archive_models'):
                    st.caption("Архивная GRU доступна для повторов с журналом событий из набора 50 демок.")
            else:
                gru_report = read_gru_report(folder)
                if gru_report is not None:
                    count = gru_report["train_demos"] + gru_report["test_demos"]
                    choices[f"GRU · события + позиции · {count} демо"] = GRU_MODEL_KEY
        equipment_choices = [(label, key) for label, key in [
            ("С экипировкой и позициями · 50 демо", EQUIPMENT_POSITION),
            ("С экипировкой без позиций · 50 демо", EQUIPMENT_BASE),
            ("GRU · события + позиции + экипировка · 50 демо", EQUIPMENT_GRU),
            ("MLP · позиции + экипировка · 50 демо", EQUIPMENT_MLP),
        ] if equipment_model_ready(folder, key)]
        for text, key in [("С экипировкой и позициями", EQUIPMENT_POSITION_70),
                          ("С экипировкой без позиций", EQUIPMENT_BASE_70),
                          ("GRU · события + позиции + экипировка", EQUIPMENT_GRU_70),
                          ("MLP · позиции + экипировка", EQUIPMENT_MLP_70)]:
            if equipment_model_ready(folder, key):
                count = len(json.loads((equipment_dataset_folder(folder, 70) / "position_demos.json").read_text(encoding="utf-8")))
                equipment_choices.append((f"{text} · {count} демо", key))
        for text, key in [("LR · зоны + C4", TACTICAL_POSITION_70),
                          ("GRU · события + зоны + C4", TACTICAL_GRU_70),
                          ("MLP · зоны + C4", TACTICAL_MLP_70)]:
            if equipment_model_ready(folder, key):
                count = len(json.loads((equipment_dataset_folder(folder, 70) / "position_demos.json").read_text(encoding="utf-8")))
                equipment_choices.append((f"{text} · {count} демо", key))
        for text, key in [("LR · настроенные параметры · зоны + C4", TUNED_POSITION_70),
                          ("GRU · настроенные параметры · зоны + C4", TUNED_GRU_70),
                          ("MLP · настроенные параметры · зоны + C4", TUNED_MLP_70)]:
            if equipment_model_ready(folder, key):
                count = len(json.loads((equipment_dataset_folder(folder, 70) / "position_demos.json").read_text(encoding="utf-8")))
                equipment_choices.append((f"{text} · {count} демо", key))
        if equipment_model_ready(folder, HGB_POSITION_70):
            count = len(json.loads((equipment_dataset_folder(folder, 70) / "position_demos.json").read_text(encoding="utf-8")))
            equipment_choices.append((f"HistGradientBoosting · зоны + C4 · {count} демо", HGB_POSITION_70))
        if equipment_model_ready(folder, HGB_REGULARIZED_70):
            count = len(json.loads((equipment_dataset_folder(folder, 70) / "position_demos.json").read_text(encoding="utf-8")))
            equipment_choices.append((f"HGB · регуляризация · {count} демо", HGB_REGULARIZED_70))
        if index_file.exists() and equipment_choices:
            replay_index = json.loads(index_file.read_text(encoding="utf-8"))
            for label, key in equipment_choices:
                if key in REPLAY_LABELS.values() and imported_package_ready(replay_folder, replay_index):
                    choices[label] = key
                    continue
                try:
                    equipment_source_metadata(folder, replay_index.get("source_demo"), replay_index.get("source_sha256"), equipment_stage(key))
                except EventReplayUnavailable:
                    continue
                else:
                    choices[label] = key
        available100 = {}
        if models100 and index_file.exists():
            replay_index = json.loads(index_file.read_text(encoding="utf-8"))
            compatible = imported_package_ready(replay_folder, replay_index)
            if not compatible:
                try:
                    equipment_source_metadata(folder, replay_index.get('source_demo'), replay_index.get('source_sha256'), 100)
                    compatible = True
                except EventReplayUnavailable:
                    pass
            if compatible:
                ordered100 = sorted(models100, key=lambda key: not models100[key]['default'])
                available100 = {models100[key]['label']: key for key in ordered100}
                choices.update(available100)
        with st.expander("Архив моделей повтора", expanded=False):
            show_archive_models = st.checkbox("Показать все сохранённые модели", key="replay_archive_models")
            st.caption(f"Основной показ использует три модели на {100 if models100 else 70} демо. Предыдущие варианты сохранены для сравнения.")
        if not show_archive_models:
            available_keys = set(choices.values())
            choices = available100 or {label: key for label, key in REPLAY_LABELS.items() if key in available_keys}
            if not choices:
                st.info("Для этого повтора пока нет данных основных моделей. Выберите демонстрационный раунд Aurora — Spirit или откройте архив моделей.")
                st.stop()
        if st.session_state.get('defense_replay_model') not in choices:
            st.session_state['defense_replay_model'] = next(iter(choices))
        choice = st.selectbox("Прогноз раунда", list(choices), key="defense_replay_model")
        model_file = choices[choice]
        calibrated = False
        if model_file in MODELS100_KEYS and models100[model_file]['calibrated_available']:
            calibrated = st.checkbox('Калибровка вероятностей LR', value=False, key='use_lr100_calibration',
                help='Поправка к процентам выбрана по проверке внутри 76 обучающих матчей.')
        elif model_file == TUNED_POSITION_70 and calibration_revision(folder):
            calibrated = st.checkbox('Калибровка вероятностей LR', value=False, key='use_lr_calibration',
                help='Сохранённая поправка к процентам, настроенная только на обучающих матчах. '
                     'Улучшение небольшое; этот режим не гарантирует правильный исход.')
        prediction_label = choice + (' · с калибровкой' if calibrated else '')
        if model_file == "position_model.joblib":
            pilot_metrics = json.loads((folder / "position_model_metrics.json").read_text(encoding="utf-8"))
            with_positions = pilot_metrics["models"]["С позициями"]["accuracy"]
            without_positions = pilot_metrics["models"]["Без позиций"]["accuracy"]
            st.caption(f"Проверка на {pilot_metrics['test_demos']} тестовых демках: "
                       f"с позициями {with_positions:.1%}, без них {without_positions:.1%}.")
            st.caption("Выбранная модель: " + pilot_metrics["models"]["С позициями"]["algorithm"])
        if model_file == GRU_MODEL_KEY:
            gru_report = read_gru_report(folder)
            gru_scores = gru_report["models"]["События + позиции"]
            st.caption(f"GRU: accuracy {gru_scores['accuracy']:.2%}, Brier {gru_scores['brier']:.5f} "
                       f"на тех же {gru_report['test_demos']} контрольных матчах. "
                       "Прогноз учитывает только события до выбранного кадра.")
        if model_file in EQUIPMENT_KEYS and show_archive_models:
            stage, kind = equipment_stage(model_file), equipment_kind(model_file)
            report = (read_regularized_model_report(folder) if model_file == HGB_REGULARIZED_70 else
                      read_hgb_report(folder) if model_file == HGB_POSITION_70 else
                      read_tactical_report(folder, kind, tuned=model_file in TUNED_KEYS) if model_file in TACTICAL_KEYS else
                      read_state_mlp_report(folder, stage) if kind == EQUIPMENT_MLP else
                      read_equipment_report(folder, neural=kind == EQUIPMENT_GRU, stage=stage))
            variant = "События + позиции" if kind == EQUIPMENT_GRU else (
                "Без позиций" if kind == EQUIPMENT_BASE else "С позициями")
            scores = report["models"][variant]
            prefix = "С зонами и C4 в дополнение к позициям и экипировке" if model_file in TACTICAL_KEYS else "С оружием, бронёй и гранатами"
            st.caption(f"{prefix}: {scores['algorithm']}; "
                       f"accuracy {scores['accuracy']:.2%}, Brier {scores['brier']:.5f} "
                       f"на тех же {report['test_demos']} контрольных матчах. Экипировка берётся на точном tick кадра.")
            if stage == 70:
                st.caption(f"В обучении {report['train_demos']} демок; отдельные 5 матчей уже оценивались "
                           "и используются для повторного мониторинга.")
            if kind == EQUIPMENT_MLP:
                st.caption(("MLP получает числовые признаки текущего состояния, включая зоны и C4. "
                            if model_file in TACTICAL_KEYS else "MLP получает 74 числовых признака текущего состояния. ") +
                           "Историю событий она не обрабатывает; этим она отличается от GRU.")
            if model_file in TACTICAL_KEYS:
                st.caption("Зоны — приближённая ручная 2D-разметка Mirage, без различения этажей. "
                           "Положение C4 берётся из текущего инвентаря или последнего уже наблюдавшегося события; "
                           "события после выбранного кадра не используются.")
            if model_file == HGB_REGULARIZED_70:
                st.caption("Регуляризация ограничивает сложность деревьев. Число деревьев и остальные параметры "
                           "выбраны по проверочным прогнозам внутри обучающих матчей; все исходные кадры сохранены.")
                if not report.get("selected_for_use", False):
                    st.caption("Этот вариант сохранён для сравнения; по OOF прежний HGB остался лучшим.")
            if model_file in TUNED_KEYS or model_file in HGB_KEYS:
                render_tuned_parameters(report)
        if model_file in MODELS100_KEYS:
            score = models100[model_file]['metrics']
            if calibrated:
                score = load_registry100(folder)['_release']['comparison']['cohorts']['control9']['lr100_calibrated']
                accuracy = score['accuracy']
            else:
                accuracy = score['test_accuracy']
            st.caption(f"{prediction_label}: {accuracy:.2%} на 9 прежних контрольных демо. "
                       "В обучении 76 матчей; сравнение на 10 новых контрольных — в разделе «Анализ модели».")
        elif not show_archive_models:
            selected_definition = next(item for item in DEFENSE_MODELS if item['replay_key'] == model_file)
            score = read_defense_results(folder)['monitoring9_models'][selected_definition['id']]
            if calibrated:
                score = read_calibration(folder)['control9']['calibrated']
            st.caption(f"{prediction_label}: {score['accuracy']:.2%} на 9 контрольных демо. "
                       "Прогноз использует только состояние до выбранного момента; это оценка вероятности, а не гарантия.")
        if index_file.exists():
            revision = (models100[model_file]['revision'] if model_file in MODELS100_KEYS else
                        equipment_revision(folder, model_file) if model_file in EQUIPMENT_KEYS else
                        artifact_revision(folder) if model_file == GRU_MODEL_KEY else ())
            model_path = (folder / models100[model_file]['artifacts'][0] if model_file in MODELS100_KEYS else
                          equipment_model_path(folder, model_file) if model_file in EQUIPMENT_KEYS else
                          artifact_folder(folder) / "model.keras" if model_file == GRU_MODEL_KEY else folder / model_file)
            try:
                index, replays = load_match(str(replay_folder), index_file.stat().st_mtime_ns,
                                            model_path.stat().st_mtime_ns, model_file, revision,
                                            calibrated, revision if model_file in MODELS100_KEYS else
                                            calibration_revision(folder) if calibrated else ())
            except (EventReplayUnavailable, ImportError, RuntimeError, OSError) as error:
                if model_file != GRU_MODEL_KEY and model_file not in EQUIPMENT_KEYS and model_file not in MODELS100_KEYS:
                    raise
                if isinstance(error, ImportError) and (equipment_kind(model_file) == EQUIPMENT_MLP or model_file == 'mlp100'):
                    st.warning("Для MLP нужны нейросетевые библиотеки из requirements-neural.txt. "
                               "Сейчас можно выбрать логистическую регрессию или HGB; их прогнозы работают без TensorFlow.")
                else:
                    st.error(f"Не удалось рассчитать выбранный прогноз: {error}")
                st.stop()
            rounds = [item["round"] for item in index["rounds"]]
            if view == 'Разбор матча':
                review = build_match_review(index, replays, prediction_label,
                                            model_key=model_file + ('_calibrated' if calibrated else ''))
                jump = render_match_review(review, key_prefix='match_review', radar_path=replay_folder / 'radar.png')
                if jump:
                    st.session_state['pending_episode_jump'] = {'source': str(replay_folder), **jump}
                    st.session_state['navigate_to'] = 'Повтор матча'
                    st.rerun()
                st.stop()
            jump = st.session_state.pop('pending_episode_jump', None)
            if st.session_state.get('replay_round_source') != str(replay_folder):
                st.session_state['replay_round'] = index['default_round']
                st.session_state['replay_round_source'] = str(replay_folder)
            if jump and jump['source'] == str(replay_folder) and jump['round'] in rounds:
                st.session_state['replay_round'] = jump['round']
            else:
                jump = None
            if st.session_state.get('replay_round') not in rounds:
                st.session_state['replay_round'] = index['default_round']
            chosen = st.selectbox(f"Раунд демки · доступно {len(rounds)}", rounds, key='replay_round')
            replay = dict(replays[chosen])
            if jump:
                replay['initial_time'] = jump['time']
            with st.expander("Сводка всех раундов: стартовый прогноз и крупнейший сдвиг"):
                st.dataframe(pd.DataFrame([{
                    "Раунд": number,
                    "Старт CT": f"{item['summary']['initial_ct_probability']:.0%}",
                    "Событие рядом со сдвигом": (item['summary']['biggest_event'] or {}).get("text", "—"),
                    "Сдвиг CT, п.п.": (item['summary']['biggest_event'] or {}).get("delta_pp"),
                } for number, item in replays.items()]), hide_index=True)
            if model_file == GRU_MODEL_KEY or equipment_kind(model_file) == EQUIPMENT_GRU:
                neural_dir = equipment_model_path(folder, model_file).parent if model_file in EQUIPMENT_KEYS else None
                dataset_dir = equipment_dataset_folder(folder, equipment_stage(model_file)) if model_file in EQUIPMENT_KEYS else None
                render_event_round_log(folder, replay["event_context"]["source_sha256"], chosen,
                                       model_dir=neural_dir, dataset_dir=dataset_dir)
        else:
            replay = json.loads((replay_folder / "replay.json").read_text(encoding="utf-8"))
            replay_model = joblib.load(folder / model_file)
            replay = predict_replay(replay, replay_model)
            replay["model_metrics"] = replay_model["metrics"]
            if view == 'Разбор матча':
                index = {'source_demo': replay_folder.name, 'map': replay['map'],
                         'rounds': [{'round': replay['round']}]}
                review = build_match_review(index, {replay['round']: replay}, choice, model_key=model_file)
                render_match_review(review, key_prefix='match_review', radar_path=replay_folder / 'radar.png')
                st.stop()
        radar = base64.b64encode((replay_folder / "radar.png").read_bytes()).decode("ascii")
        payload = json.dumps(replay, ensure_ascii=False).replace("<", "\\u003c")
        html = (folder / "replay_ui.html").read_text(encoding="utf-8")
        if model_file in TACTICAL_KEYS or model_file in MODELS100_KEYS:
            html = add_tactical_overlay(html)
        html = html.replace("__REPLAY_JSON__", payload).replace("__RADAR_BASE64__", radar)
        components.html(html, height=1050, scrolling=False)
        st.stop()

if view == "Повтор матча" and not replay_sources:
    st.info("Подготовленный повтор не найден. Проверьте папку data/sample_replay; результаты моделей доступны ниже.")
if models100:
    render_models100_analysis(folder)
    with st.expander('Версия на 70 демо и предыдущие исследования', expanded=False):
        render_defense_analysis(folder)
        render_calibration_analysis(folder)
else:
    render_defense_analysis(folder)
    with st.expander('Проверка вероятностей и калибровка LR', expanded=False):
        render_calibration_analysis(folder)
