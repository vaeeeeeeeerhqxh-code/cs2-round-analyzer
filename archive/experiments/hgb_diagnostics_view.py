"""Read-only diagnosis of saved HGB models, errors and event-gated coverage."""

import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st

DIAGNOSTICS_PATH = Path('reports/2026-12-06/hgb_diagnostics')
ORDER = ['baseline', 'interactions', 'motion']
LABELS = {'baseline': 'HGB · 136 признаков', 'interactions': 'HGB · 180 признаков',
          'motion': 'HGB · 224 признака'}
SECTIONS = ['Обучение и проверка', 'Ошибки на карте', 'После первого события']
COHORTS = {'9 контрольных матчей': 'monitoring9', '5 контрольных матчей': 'reused5',
           'OOF · обучающие матчи': 'oof'}


def _read(path):
    try:
        result = json.loads(Path(path).read_text(encoding='utf-8'))
        return result if isinstance(result, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _number(value, percent=False):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value) * (100 if percent else 1)


def _score(value, name='accuracy', percent=False):
    return _number(value.get(name), percent) if isinstance(value, dict) else None


def _safe_image(root, relative):
    """Images belong to the diagnostic artifact directory, never arbitrary paths."""
    if not isinstance(relative, str):
        return None
    root = Path(root).resolve()
    target = (root / relative).resolve()
    allowed = (root / DIAGNOSTICS_PATH).resolve()
    return target if target.is_relative_to(allowed) and target.is_file() else None


def render_hgb_diagnostics(root):
    root = Path(root)
    base = root / DIAGNOSTICS_PATH
    names = ['train_validation.json', 'error_cases.json', 'event_gates.json']
    if not any((base / name).is_file() for name in names):
        return
    with st.expander('Диагностика точности и ошибки на карте', expanded=False):
        section = st.radio('Что разобрать', SECTIONS, horizontal=True, key='hgb_diagnostic_section')
        st.caption('Диагностика сохранённых моделей. Обучение, исходные метрики и поведение прогноза не меняются.')
        if section == SECTIONS[0]:
            _render_training(root, _read(base / names[0]))
        elif section == SECTIONS[1]:
            _render_errors(root, _read(base / names[1]))
        else:
            _render_gates(_read(base / names[2]))


def _render_training(root, report):
    if not report or not isinstance(report.get('models'), dict):
        st.info('Сравнение обучения и проверки пока готовится.')
        return
    rows = []
    for key in ORDER:
        result = report['models'].get(key)
        if not isinstance(result, dict):
            st.info('Сравнение обучения и проверки пока не завершено.')
            return
        rows.append({'Версия HGB': result.get('label', LABELS[key]),
                     'На обучении, %': _score(result.get('final_train'), percent=True),
                     'OOF, %': _score(result.get('oof'), percent=True),
                     'Контроль 9, %': _score(result.get('monitoring9'), percent=True),
                     'Контроль 5, %': _score(result.get('reused5'), percent=True),
                     'Разрыв обучение − OOF, п.п.': _number(result.get('gap_train_oof_pp'))})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch', column_config={
        key: st.column_config.NumberColumn(format='%.2f') for key in rows[0] if key != 'Версия HGB'})
    st.caption('«На обучении» — прогноз на уже знакомых модели матчах; это не оценка качества на новых данных. '
               'В OOF каждый матч проверялся моделью, которая на нём не обучалась. '
               'OOF уже использовался для выбора параметров и признаков, а оба контроля — для повторного мониторинга.')
    image = _safe_image(root, (DIAGNOSTICS_PATH / 'train_validation.png').as_posix())
    if image:
        st.image(str(image), width='stretch')
    st.caption('Заметный разрыв между обучением и OOF согласуется с переобучением. '
               'Он не доказывает единственную причину ошибок и не устанавливает предел достижимой точности. '
               'Для разбора конкретных ситуаций откройте «Ошибки на карте».')


def _render_errors(root, report):
    cases = report.get('cases', []) if report else []
    if not cases:
        st.info('Карты ошибочных прогнозов пока готовятся.')
        return
    valid = [case for case in cases if isinstance(case, dict) and case.get('case_id')]
    if not valid:
        st.info('Карты ошибочных прогнозов пока не завершены.')
        return
    by_id = {case['case_id']: case for case in valid}
    st.caption('Ошибки исходной модели HGB на 136 признаках; новые версии сопоставлены с ней в материалах разбора.')
    choice = st.selectbox('Эпизод', list(by_id), format_func=lambda key: by_id[key].get('title', key),
                          key='hgb_error_case')
    case = by_id[choice]
    st.caption(report.get('selection_warning', 'Это специально отобранные ошибки, а не случайная выборка.'))
    a, b, c = st.columns(3)
    confidence = _number(case.get('predicted_confidence'), percent=True)
    a.metric('Прогноз модели', f"{case.get('predicted_side', '—')} · {confidence:.1f}%" if confidence is not None else '—')
    b.metric('Фактический победитель', case.get('actual_winner', '—'))
    elapsed = _number(case.get('elapsed'))
    c.metric('Момент прогноза', f'{elapsed:.1f} с' if elapsed is not None else '—')
    st.caption(f"{case.get('demo_filename', '')} · раунд {case.get('round', '—')} · "
               'фактический исход и последующие события показаны только для разбора ошибки.')
    image = _safe_image(root, case.get('map_file'))
    if image:
        st.image(str(image), width='stretch')
    else:
        st.info('Изображение этого эпизода пока недоступно.')
    if case.get('observed_facts'):
        st.markdown('**Что подтверждается данными**')
        for text in case['observed_facts']:
            st.write('• ' + str(text))
    if case.get('hypotheses'):
        st.markdown('**Что проверить следующим экспериментом**')
        st.caption('Это гипотезы; выбранные ошибки сами по себе не доказывают причину поражения или ошибки модели.')
        for text in case['hypotheses']:
            st.write('• ' + str(text))
    if case.get('limitations'):
        st.caption(' '.join(str(value) for value in case['limitations']))


def _render_gates(report):
    if not report or not isinstance(report.get('cohorts'), dict):
        st.info('Проверка прогноза после первого события пока готовится.')
        return
    control = st.radio('Выборка диагностики', list(COHORTS), horizontal=True, key='hgb_gate_cohort')
    cohort = report['cohorts'].get(COHORTS[control])
    if not isinstance(cohort, dict):
        st.info('Результаты для этой выборки пока готовятся.')
        return
    available = [key for key in ORDER if key in cohort.get('models', {})]
    if not available:
        st.info('Результаты моделей пока готовятся.')
        return
    variant = st.selectbox('Версия HGB для правил старта', available, format_func=LABELS.get,
                           key='hgb_gate_variant')
    rules = cohort['models'][variant].get('rules', {})
    rows = []
    for definition in report.get('fixed_rules', []):
        key = definition['id']
        if key not in rules:
            continue
        row = rules[key]
        first = row.get('first_eligible', {})
        rows.append({'Начало прогноза': definition.get('label', key),
                     'Accuracy оставшихся кадров, %': _score(row.get('metrics'), percent=True),
                     'Охват кадров, %': _number(row.get('coverage'), percent=True),
                     'Охват раундов, %': _number(row.get('round_coverage'), percent=True),
                     'Первый прогноз раунда, %': _score(first.get('metrics', first), percent=True)})
    if not rows:
        st.info('Сравнение правил старта пока не завершено.')
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch', column_config={
        key: st.column_config.NumberColumn(format='%.2f') for key in rows[0] if key != 'Начало прогноза'})
    st.caption('Охват показывает, какая доля всех кадров или раундов остаётся после правила. '
               '«Первый прогноз» оценивает только первый доступный кадр каждого охваченного раунда. '
               'Начало отсчитывается отдельно для каждого раунда; START не считается игровым событием.')
    trigger = cohort.get('trigger_summary', {}).get('first_event', {})
    median = _number(trigger.get('elapsed_seconds', {}).get('median'))
    if median is not None:
        st.caption(f'Первое игровое событие в этой выборке: медиана {median:.2f} с от начала раунда. '
                   'Первое событие может произойти раньше 20-й секунды, поэтому это правило не равнозначно пропуску первых 20 секунд.')
    st.info('Рост accuracy после исключения ранних кадров — результат на более узком наборе ситуаций. '
            'Модель не переобучалась, её общая точность не изменилась. Правило старта в воспроизведении пока не включено.')
    st.caption('Правила зафиксированы до расчёта и сравниваются описательно. '
               'Контрольные матчи уже просматривались; это не независимая проверка выбранного нового правила.')
