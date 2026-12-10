"""Read-only comparison of player-set input with the preserved HGB/LR baselines."""

import json
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


EXPERIMENT_PATH = Path('data/position_dataset_70/deep_sets/experiment')
ORDER = ['hgb', 'lr', 'deep_sets']
ROUTE = 'Deep Sets · данные игроков'
COHORTS = {'9 контрольных матчей': 'monitoring9_models',
           '5 дополнительных контрольных матчей': 'models'}
PHASES = {'five_v_five_preplant': '5v5, до установки',
          'losses_preplant': 'Есть потери, до установки',
          'postplant': 'После установки C4'}
SECTIONS = {'train_models': 22808, 'oof_models': 22808,
            'monitoring9_models': 3948, 'models': 2334}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def read_deep_sets_report(root):
    """Do not replace the existing view with an incomplete/new-population report."""
    try:
        report = json.loads((Path(root) / EXPERIMENT_PATH / 'comparison.json').read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    if (not isinstance(report, dict) or report.get('schema_version') != 1
            or report.get('experiment') != 'deep_sets' or report.get('variant_order') != ORDER
            or report.get('selected_variant') not in ORDER or report.get('threshold') != .5
            or report.get('parameter_search') is not False
            or report.get('monitoring_used_for_selection') is not False
            or report.get('fresh_holdout') is not False
            or report.get('all_original_states_kept') is not True
            or report.get('baseline_predictions_reused') is not True):
        return None
    variants = report.get('variants')
    if not isinstance(variants, dict) or set(variants) != set(ORDER):
        return None
    for item in variants.values():
        if (not isinstance(item, dict) or not isinstance(item.get('label'), str)
                or not item['label'].strip()):
            return None
    counts = report.get('counts')
    expected = {'dataset_demos': 70, 'train_demos': 56, 'train_states': 22808,
                'test_demos': 9, 'test_states': 3948, 'holdout_demos': 5, 'holdout_states': 2334}
    if not isinstance(counts, dict) or any(counts.get(key) != value for key, value in expected.items()):
        return None
    phases = report.get('phase_metrics')
    if not isinstance(phases, dict) or set(phases) != set(SECTIONS):
        return None
    for section, count in SECTIONS.items():
        records, phase_records = report.get(section), phases[section]
        if (not isinstance(records, dict) or set(records) != set(ORDER)
                or not isinstance(phase_records, dict) or set(phase_records) != set(ORDER)):
            return None
        phase_counts = None
        for key in ORDER:
            score, slices = records[key], phase_records[key]
            if (not isinstance(score, dict)
                    or not all(_number(score.get(metric)) for metric in ['accuracy', 'brier', 'round_weighted_brier'])
                    or not isinstance(slices, dict) or set(slices) != set(PHASES)):
                return None
            sizes = []
            for phase in PHASES:
                value = slices[phase]
                if (not isinstance(value, dict) or type(value.get('states')) is not int
                        or not 0 < value['states'] <= count
                        or not all(_number(value.get(metric)) for metric in ['accuracy', 'brier'])):
                    return None
                sizes.append(value['states'])
            if sum(sizes) != count or phase_counts is not None and sizes != phase_counts:
                return None
            phase_counts = sizes
    return report


def comparison_rows(report, section):
    rows = []
    for key in ORDER:
        train, oof, control = (report[name][key] for name in ['train_models', 'oof_models', section])
        rows.append({'Модель': report['variants'][key]['label'],
                     'На обучении, %': 100 * train['accuracy'], 'OOF, %': 100 * oof['accuracy'],
                     'Контроль, %': 100 * control['accuracy'], 'Brier OOF ↓': oof['brier'],
                     'Brier контроля ↓': control['brier'],
                     'Brier контроля по раундам ↓': control['round_weighted_brier']})
    return pd.DataFrame(rows)


def phase_rows(report, section):
    rows = []
    for phase, label in PHASES.items():
        sizes = report['phase_metrics'][section]['deep_sets'][phase]['states']
        row = {'Ситуация': label, 'Состояний': sizes, 'Доля, %': 100 * sizes / SECTIONS[section]}
        row.update({report['variants'][key]['label']: 100 * report['phase_metrics'][section][key][phase]['accuracy']
                    for key in ORDER})
        rows.append(row)
    return pd.DataFrame(rows)


def render_deep_sets(root, report):
    variants = report['variants']
    st.caption('70 демо: 56 для обучения, 9 + 5 для контроля. Те же пять разбиений по целым матчам, '
               'порог 0.5 и все исходные состояния, включая 5v5 до первого убийства.')
    st.markdown('**Deep Sets получает состояние каждого игрока:** координаты, HP, броню, оружие и гранаты. '
                'Общий обработчик игроков → отдельные суммы CT и T → объединение с 136 признаками раунда → вероятность CT.')
    selected = report['selected_variant']
    st.markdown(f"**Лучший результат OOF в этом сравнении: {variants[selected]['label']}.**")
    strongest = max(['hgb', 'lr'], key=lambda key: report['oof_models'][key]['accuracy'])
    difference = 100 * (report['oof_models']['deep_sets']['accuracy'] - report['oof_models'][strongest]['accuracy'])
    st.caption(f"Deep Sets относительно {variants[strongest]['label']} по OOF: {difference:+.2f} п.п. "
               'Это сравнение сохранённых результатов; контрольные матчи не участвовали в выборе.')

    chart_rows = [{'Выборка': label, 'Модель': variants[key]['label'],
                   'Accuracy, %': 100 * report[section][key]['accuracy']}
                  for section, label in [('oof_models', 'OOF'), ('monitoring9_models', 'Контроль 9'), ('models', 'Контроль 5')]
                  for key in ORDER]
    labels = [variants[key]['label'] for key in ORDER]
    chart = alt.Chart(pd.DataFrame(chart_rows)).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X('Выборка:N', sort=['OOF', 'Контроль 9', 'Контроль 5'], title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset('Модель:N', sort=labels),
        y=alt.Y('Accuracy, %:Q', scale=alt.Scale(domain=[0, 100])),
        color=alt.Color('Модель:N', scale=alt.Scale(domain=labels, range=['#8395ab', '#55bfff', '#65dca8']),
                        legend=alt.Legend(orient='bottom', title=None)),
        tooltip=['Выборка', 'Модель', alt.Tooltip('Accuracy, %:Q', format='.2f')]).properties(height=245)
    st.altair_chart(chart, width='stretch')

    control = st.radio('Контроль для Deep Sets', list(COHORTS), horizontal=True, key='deep_sets_control')
    section = COHORTS[control]
    frame = comparison_rows(report, section)
    st.dataframe(frame, hide_index=True, width='stretch', column_config={
        name: st.column_config.NumberColumn(format='%.5f' if 'Brier' in name else '%.2f')
        for name in frame.columns if name != 'Модель'})
    st.caption('На обучении — знакомые модели данные. OOF — прогнозы для исключённых из обучения матчей. '
               'Меньше Brier — точнее вероятности. Оба контроля уже просматривались, это не новый независимый тест. '
               'Старая модель в повторе матча автоматически не заменяется.')

    with st.expander('Ситуации 5v5, устройство сети и подробные метрики', expanded=False):
        phase_section = st.radio('Разбор по ситуации', ['OOF · обучающие матчи', *COHORTS],
                                 horizontal=True, key='deep_sets_phase_control')
        phase_key = 'oof_models' if phase_section == 'OOF · обучающие матчи' else COHORTS[phase_section]
        phase_frame = phase_rows(report, phase_key)
        st.dataframe(phase_frame, hide_index=True, width='stretch', column_config={
            name: st.column_config.NumberColumn(format='%d' if name == 'Состояний' else '%.2f')
            for name in phase_frame.columns if name != 'Ситуация'})
        st.caption('В этой таблице — accuracy в процентах. Три ситуации покрывают все состояния выбранной выборки. '
                   '5v5 до установки не обязательно означает первые 20 секунд. '
                   'Улучшение в одной ситуации не заменяет общую оценку.')
        st.markdown('**Как обучали:** небольшая фиксированная архитектура. Внутри каждой обучающей части '
                    'отдельные целые матчи определяют число эпох; затем сеть заново обучается на всей этой части. '
                    'Внешняя проверочная часть не выбирает момент остановки. Масштабирование и словарь оружия '
                    'строятся только по соответствующим обучающим данным.')
        st.caption('Имена и SteamID не подаются модели. Порядок игроков не меняет прогноз, погибшие игроки '
                   'исключаются маской. Сеть не получает будущие события; координаты не дают ей видимость сквозь стены. '
                   'Deep Sets пока доступна в анализе, а не в повторе матча.')
        key = st.selectbox('Модель для подробностей Deep Sets', ORDER, index=ORDER.index(selected),
                           format_func=lambda value: variants[value]['label'], key='deep_sets_detail')
        score = report[section][key]
        if score.get('confusion_matrix'):
            st.markdown('**Confusion matrix** · строки — факт, столбцы — прогноз')
            st.dataframe(pd.DataFrame(score['confusion_matrix'], index=['Факт T', 'Факт CT'],
                                     columns=['Прогноз T', 'Прогноз CT']), width='stretch')
        classification = {name: value for name, value in score.get('classification_report', {}).items()
                          if isinstance(value, dict)}
        if classification:
            st.markdown('**Classification report**')
            st.dataframe(pd.DataFrame(classification).T, width='stretch')
        configuration = report.get('config')
        if isinstance(configuration, dict):
            st.dataframe(pd.DataFrame([{'Параметр сети': name, 'Значение': json.dumps(value, ensure_ascii=False)}
                                      for name, value in configuration.items()]), hide_index=True, width='stretch')
        image = Path(root) / EXPERIMENT_PATH / 'comparison.png'
        if image.is_file():
            st.download_button('Скачать сравнение Deep Sets (PNG)', image.read_bytes(),
                               file_name='deep_sets_comparison.png', mime='image/png')
