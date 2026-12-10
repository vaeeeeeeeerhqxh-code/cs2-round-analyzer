"""Compact before/after comparison for the frozen HGB regularization search."""

import json
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

REGULARIZATION_PATH = Path('data/position_dataset_70/tactical/hgb_regularized')
ORDER = ['baseline', 'regularized']
LABELS = {'baseline': 'HGB · прежние параметры', 'regularized': 'HGB · регуляризация'}
COHORTS = {'9 контрольных матчей': 'monitoring9_models',
           '5 дополнительных контрольных матчей': 'models'}


def read_regularization_report(root):
    """Do not expose incomplete scores or a changed evaluation population."""
    try:
        report = json.loads((Path(root) / REGULARIZATION_PATH / 'comparison.json').read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    if (not isinstance(report, dict) or report.get('schema_version') != 1
            or report.get('experiment') != 'hgb_regularization'
            or report.get('variant_order') != ORDER or report.get('selected_variant') not in ORDER
            or report.get('monitoring_used_for_selection') is not False
            or report.get('fresh_holdout') is not False
            or report.get('baseline_predictions_reused') is not True
            or report.get('threshold') != .5 or report.get('features_unchanged') is not True):
        return None
    variants = report.get('variants', {})
    if not isinstance(variants, dict) or set(variants) != set(ORDER):
        return None
    for item in variants.values():
        if (not isinstance(item, dict) or not isinstance(item.get('label'), str)
                or not item['label'].strip() or item.get('feature_count') != 136
                or not isinstance(item.get('parameters'), dict)):
            return None
    for section in ['train_models', 'oof_models', 'monitoring9_models', 'models']:
        scores = report.get(section, {})
        if not isinstance(scores, dict) or set(scores) != set(ORDER):
            return None
        for score in scores.values():
            if not isinstance(score, dict):
                return None
            for metric in ['accuracy', 'brier', 'round_weighted_brier']:
                value = score.get(metric)
                if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                    return None
    expected = {'dataset_demos': 70, 'train_demos': 56, 'train_states': 22808,
                'test_demos': 9, 'test_states': 3948, 'holdout_demos': 5, 'holdout_states': 2334}
    counts = report.get('counts', {})
    if not isinstance(counts, dict) or any(counts.get(key) != value for key, value in expected.items()):
        return None
    return report


def render_hgb_regularization(root, report):
    variants = report['variants']
    st.caption('Те же 136 признаков, 56 обучающих демо и пять разбиений по целым матчам. '
               'Ограничиваем сложность деревьев и силу подгонки под обучение. '
               'Оцениваются все исходные состояния: начало раунда не исключено.')
    selected = report['selected_variant']
    st.markdown(f"**По OOF выбрана версия: {variants[selected]['label']}.**")
    if selected == 'baseline':
        st.caption('Лучший новый вариант показан для сравнения. Его не выбираем только потому, '
                   'что разрыв между обучением и проверкой стал меньше.')
    else:
        st.caption('Выбор сделан по accuracy на проверочных частях обучающих матчей; '
                   'контрольные результаты не использованы для выбора.')
    differences = {key: 100 * (report[key]['regularized']['accuracy'] - report[key]['baseline']['accuracy'])
                   for key in ['oof_models', 'monitoring9_models', 'models']}
    st.caption(f"Изменение accuracy новой версии: OOF {differences['oof_models']:+.2f} п.п.; "
               f"контроль 9 {differences['monitoring9_models']:+.2f} п.п.; "
               f"контроль 5 {differences['models']:+.2f} п.п.")
    if differences['monitoring9_models'] <= 0 and differences['models'] <= 0:
        st.info('На обоих контрольных наборах accuracy не выросла. '
                'Уменьшение разрыва между обучением и OOF ещё не означает улучшение прогноза на других матчах.')

    chart_rows = []
    split_labels = [('train_models', 'На обучении'), ('oof_models', 'OOF'),
                    ('monitoring9_models', 'Контроль 9'), ('models', 'Контроль 5')]
    for section, label in split_labels:
        for key in ORDER:
            chart_rows.append({'Выборка': label, 'Версия': variants[key]['label'],
                               'Accuracy, %': 100 * report[section][key]['accuracy'], 'Порядок': key})
    chart = alt.Chart(pd.DataFrame(chart_rows)).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X('Выборка:N', sort=[label for _, label in split_labels], title=None,
                axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset('Версия:N', sort=[variants[key]['label'] for key in ORDER]),
        y=alt.Y('Accuracy, %:Q', scale=alt.Scale(domain=[0, 100])),
        color=alt.Color('Версия:N', scale=alt.Scale(domain=[variants[key]['label'] for key in ORDER],
                        range=['#8395ab', '#55bfff']), legend=alt.Legend(orient='bottom', title=None)),
        tooltip=['Выборка', 'Версия', alt.Tooltip('Accuracy, %:Q', format='.2f')],
    ).properties(height=255)
    st.altair_chart(chart, width='stretch')

    control = st.radio('Контроль для таблицы', list(COHORTS), horizontal=True, key='regularization_control')
    records = report[COHORTS[control]]
    rows = []
    for key in ORDER:
        training, oof, monitoring = report['train_models'][key], report['oof_models'][key], records[key]
        rows.append({'Версия HGB': variants[key]['label'],
                     'На обучении, %': training['accuracy'] * 100, 'OOF, %': oof['accuracy'] * 100,
                     'Разрыв, п.п.': (training['accuracy'] - oof['accuracy']) * 100,
                     'Контроль, %': monitoring['accuracy'] * 100, 'Brier ↓': monitoring['brier'],
                     'Brier по раундам ↓': monitoring['round_weighted_brier']})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch', column_config={
        name: st.column_config.NumberColumn(format='%.5f' if 'Brier' in name else '%.2f')
        for name in rows[0] if name != 'Версия HGB'})
    st.caption('На обучении — знакомые модели данные. Разрыв = accuracy на обучении − OOF. '
               'Маленький разрыв сам по себе не доказывает улучшение: важны OOF и результаты переноса. '
               'Оба контроля уже использовались, это не новый независимый тест.')

    with st.expander('Параметры и подробные результаты регуляризации', expanded=False):
        parameter_rows = []
        for key in ORDER:
            for name, value in variants[key].get('parameters', {}).items():
                parameter_rows.append({'Версия': variants[key]['label'], 'Параметр': name,
                                       'Значение': json.dumps(value, ensure_ascii=False)})
        if parameter_rows:
            st.dataframe(pd.DataFrame(parameter_rows), hide_index=True, width='stretch')
        selected_key = st.selectbox('Версия для подробной проверки', ORDER,
                                   index=ORDER.index(selected),
                                   format_func=lambda key: variants[key]['label'], key='regularization_detail')
        score = records[selected_key]
        if score.get('confusion_matrix'):
            st.markdown('**Confusion matrix** · строки — факт, столбцы — прогноз')
            st.dataframe(pd.DataFrame(score['confusion_matrix'], index=['Факт T', 'Факт CT'],
                                     columns=['Прогноз T', 'Прогноз CT']), width='stretch')
        classification = {name: value for name, value in score.get('classification_report', {}).items()
                          if isinstance(value, dict)}
        if classification:
            st.markdown('**Classification report**')
            st.dataframe(pd.DataFrame(classification).T, width='stretch')
        st.caption('Критерий выбора — pooled OOF accuracy при пороге 0.5; при равенстве '
                   'учитывается Brier с равным суммарным весом раундов. '
                   'Прежняя модель включена в сравнение и остаётся доступна.')
        image = Path(root) / REGULARIZATION_PATH / 'comparison.png'
        if image.is_file():
            st.download_button('Скачать сравнение регуляризации (PNG)', image.read_bytes(),
                               file_name='hgb_regularization.png', mime='image/png')
