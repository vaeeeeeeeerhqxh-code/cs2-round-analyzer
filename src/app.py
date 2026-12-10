"""Повтор матчей и компактное сравнение сохранённых моделей CS2."""

import base64
from collections import Counter
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from equipment_replay import (EventReplayUnavailable, equipment_source_metadata,
                              reserved_holdout_source)
from replay_overlay import add_tactical_overlay
from demo_import import imported_package_ready, reserved_import_source
from demo_import_view import render_demo_import
from match_review import build_match_review
from match_review_view import render_match_review
from models_100_replay import available_models100, predict100, load_registry100
from models_100_view import render_models100_analysis, render_models100_about
from project_paths import ROOT, project_file


folder = ROOT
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
    if (source / "radar.png").exists() and (source / "index.json").exists():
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
def load_match(replay_dir, index_updated, model_updated, model_file, release_revision=(),
               calibrated=False):
    """Load predictions together with the exact-frame equipment shown beside them."""
    replay_folder = Path(replay_dir)
    index = json.loads((replay_folder / "index.json").read_text(encoding="utf-8"))
    replays = {item["round"]: json.loads((replay_folder / item["file"]).read_text(encoding="utf-8"))
               for item in index["rounds"]}
    replays = predict100(folder, index, replays, model_file, replay_dir=replay_folder,
                        calibrated=calibrated)
    return index, replays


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
    render_models100_about(folder)
    st.stop()

if replay_sources:
    if view in {"Повтор матча", "Разбор матча"}:
        if not models100:
            st.error("Три основные модели на 100 демо недоступны: сохранённая версия не прошла проверку. "
                     "Подробности — в разделе «Анализ модели».")
            st.stop()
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
        replay_index = json.loads(index_file.read_text(encoding="utf-8"))
        compatible = imported_package_ready(replay_folder, replay_index)
        if not compatible:
            try:
                equipment_source_metadata(folder, replay_index.get('source_demo'),
                                          replay_index.get('source_sha256'), 100)
                compatible = True
            except EventReplayUnavailable:
                pass
        if not compatible:
            st.info("Для этого повтора нет данных основных моделей. Выберите демонстрационный раунд "
                    "Aurora — Spirit или импортируйте демку заново.")
            st.stop()
        ordered100 = sorted(models100, key=lambda key: not models100[key]['default'])
        choices = {models100[key]['label']: key for key in ordered100}
        if st.session_state.get('defense_replay_model') not in choices:
            st.session_state['defense_replay_model'] = next(iter(choices))
        choice = st.selectbox("Прогноз раунда", list(choices), key="defense_replay_model")
        model_file = choices[choice]
        calibrated = False
        if models100[model_file]['calibrated_available']:
            calibrated = st.checkbox('Калибровка вероятностей LR', value=False, key='use_lr100_calibration',
                help='Поправка к процентам выбрана по проверке внутри 76 обучающих матчей.')
        prediction_label = choice + (' · с калибровкой' if calibrated else '')
        score = models100[model_file]['metrics']
        if calibrated:
            score = load_registry100(folder)['_release']['comparison']['cohorts']['control9']['lr100_calibrated']
            accuracy = score['accuracy']
        else:
            accuracy = score['test_accuracy']
        st.caption(f"{prediction_label}: {accuracy:.2%} на 9 прежних контрольных демо. "
                   "В обучении 76 матчей; сравнение на 10 новых контрольных — в разделе «Анализ модели».")
        revision = models100[model_file]['revision']
        model_path = folder / models100[model_file]['artifacts'][0]
        try:
            index, replays = load_match(str(replay_folder), index_file.stat().st_mtime_ns,
                                        model_path.stat().st_mtime_ns, model_file, revision, calibrated)
        except (EventReplayUnavailable, ImportError, RuntimeError, OSError) as error:
            if isinstance(error, ImportError) and model_file == 'mlp100':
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
        radar = base64.b64encode((replay_folder / "radar.png").read_bytes()).decode("ascii")
        payload = json.dumps(replay, ensure_ascii=False).replace("<", "\\u003c")
        html = project_file(folder, "replay_ui.html").read_text(encoding="utf-8")
        html = add_tactical_overlay(html)
        html = html.replace("__REPLAY_JSON__", payload).replace("__RADAR_BASE64__", radar)
        components.html(html, height=1280, scrolling=True)
        st.stop()

if view == "Повтор матча" and not replay_sources:
    st.info("Подготовленный повтор не найден. Проверьте папку data/sample_replay; результаты моделей доступны ниже.")
render_models100_analysis(folder)
