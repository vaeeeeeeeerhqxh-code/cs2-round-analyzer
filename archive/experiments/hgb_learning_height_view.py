"""Compact read-only learning curve and isolated player-height experiment."""

import json
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


EXPERIMENT_PATH = Path('data/position_dataset_70/height/hgb_experiment')
ORDER = ['baseline', 'height']
FRACTIONS = [.25, .5, .75, 1.]
SUBSET_SEEDS = [42, 137, 2026]
RANGE_KIND = 'min/max across subset-order means, not confidence interval'
COHORTS = {'9 контрольных матчей': 'monitoring9_models',
           '5 дополнительных контрольных матчей': 'models'}
FIXED_PARAMETERS = {'learning_rate': .1, 'max_leaf_nodes': 7, 'min_samples_leaf': 40,
                    'l2_regularization': 0., 'max_iter': 200, 'early_stopping': False}


def _number(value, minimum=0., maximum=1.):
    return type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum


def read_learning_height_report(root):
    """Only publish a complete comparison on the original evaluation population."""
    try:
        report = json.loads((Path(root) / EXPERIMENT_PATH / 'comparison.json').read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return None
    if (not isinstance(report, dict) or report.get('schema_version') != 1
            or report.get('experiment') != 'hgb_learning_height' or report.get('variant_order') != ORDER
            or report.get('selected_variant') not in ORDER or report.get('threshold') != .5
            or report.get('parameter_search') is not False
            or report.get('monitoring_used_for_selection') is not False
            or report.get('fresh_holdout') is not False
            or report.get('baseline_predictions_reused') is not True
            or report.get('all_original_states_kept') is not True):
        return None
    params = report.get('parameters')
    if not isinstance(params, dict) or any(params.get(key) != value for key, value in FIXED_PARAMETERS.items()):
        return None
    variants = report.get('variants')
    if not isinstance(variants, dict) or set(variants) != set(ORDER):
        return None
    for key, count in [('baseline', 136), ('height', 159)]:
        item = variants[key]
        if (not isinstance(item, dict) or not isinstance(item.get('label'), str)
                or not item['label'].strip() or item.get('feature_count') != count):
            return None
    for section in ['train_models', 'oof_models', 'monitoring9_models', 'models']:
        records = report.get(section)
        if not isinstance(records, dict) or set(records) != set(ORDER):
            return None
        for score in records.values():
            if not isinstance(score, dict) or not all(_number(score.get(key))
                    for key in ['accuracy', 'brier', 'round_weighted_brier']):
                return None
    expected = {'dataset_demos': 70, 'train_demos': 56, 'train_states': 22808,
                'test_demos': 9, 'test_states': 3948, 'holdout_demos': 5, 'holdout_states': 2334}
    counts = report.get('counts')
    if not isinstance(counts, dict) or any(counts.get(key) != value for key, value in expected.items()):
        return None
    curve = report.get('learning_curve')
    if (not isinstance(curve, dict) or curve.get('fractions') != FRACTIONS
            or curve.get('subset_seeds') != SUBSET_SEEDS or curve.get('full_endpoint_reused') is not True
            or curve.get('range_kind') != RANGE_KIND):
        return None
    points = curve.get('points')
    if not isinstance(points, list) or len(points) != 4:
        return None
    for fraction, point in zip(FRACTIONS, points):
        if not isinstance(point, dict) or point.get('fraction') != fraction:
            return None
        full = fraction == 1.
        for name, expected_value in [('repeats', 1 if full else 3), ('fold_models', 5 if full else 15),
                                     ('new_fits', 0 if full else 15)]:
            if point.get(name) != expected_value:
                return None
        for metric in ['train_accuracy', 'validation_accuracy', 'train_brier', 'validation_brier',
                       'oof_accuracy', 'oof_brier']:
            values = [point.get(f'{metric}_{suffix}') for suffix in ['min', 'mean', 'max']]
            if (not all(_number(value) for value in values)
                    or not values[0] - 1e-12 <= values[1] <= values[2] + 1e-12):
                return None
            if full and not math.isclose(values[0], values[2], abs_tol=1e-12):
                return None
        demo_counts = [point.get(f'train_demos_{suffix}') for suffix in ['min', 'mean', 'max']]
        state_counts = [point.get(f'train_states_{suffix}') for suffix in ['min', 'max']]
        if (not all(_number(value, 1, 56) for value in demo_counts)
                or not demo_counts[0] <= demo_counts[1] <= demo_counts[2]
                or not all(_number(value, 1, 22808) for value in state_counts)
                or state_counts[0] > state_counts[1]
                or not _number(point.get('paired_gap_mean_pp'), -100, 100)):
            return None
    return report


def _curve_rows(points):
    rows = []
    for point in points:
        for prefix, label in [('train', 'На обучении'), ('validation', 'На проверке внутри обучения')]:
            rows.append({'Доля матчей, %': point['fraction'] * 100, 'Выборка': label,
                         'Accuracy, %': point[f'{prefix}_accuracy_mean'] * 100,
                         'Минимум, %': point[f'{prefix}_accuracy_min'] * 100,
                         'Максимум, %': point[f'{prefix}_accuracy_max'] * 100})
    return pd.DataFrame(rows)


def render_learning_height(root, report):
    st.caption('Два отдельных эксперимента. В обоих зафиксированы прежние параметры HGB '
               'на 136 признаках: 200 деревьев, до 7 листьев, минимум 40 состояний в листе. '
               'Параметры версии с регуляризацией здесь не используются.')
    st.markdown('**1. Как влияет объём обучающих данных**')
    points = report['learning_curve']['points']
    chart = alt.Chart(_curve_rows(points)).encode(
        x=alt.X('Доля матчей, %:Q', title='Доля доступных обучающих матчей внутри каждого разбиения',
                scale=alt.Scale(domain=[20, 105]), axis=alt.Axis(values=[25, 50, 75, 100])),
        color=alt.Color('Выборка:N', scale=alt.Scale(
            domain=['На обучении', 'На проверке внутри обучения'], range=['#8395ab', '#55bfff']),
            legend=alt.Legend(orient='bottom', title=None)))
    band = chart.mark_area(opacity=.16).encode(y=alt.Y('Минимум, %:Q', title='Accuracy, %',
                                                     scale=alt.Scale(domain=[0, 100])), y2='Максимум, %:Q')
    line = chart.mark_line(point=True, strokeWidth=2).encode(
        y=alt.Y('Accuracy, %:Q', scale=alt.Scale(domain=[0, 100])),
        tooltip=['Выборка', 'Доля матчей, %', alt.Tooltip('Accuracy, %:Q', format='.2f'),
                 alt.Tooltip('Минимум, %:Q', format='.2f'), alt.Tooltip('Максимум, %:Q', format='.2f')])
    st.altair_chart((band + line).properties(height=240), width='stretch')
    st.caption('Подмножества состоят из целых демо и вложены друг в друга. Проверочные матчи пяти разбиений '
               'не меняются. Линии — среднее по пяти разбиениям, затем по трём порядкам выбора подмножеств. '
               'Полоса — минимум и максимум этих трёх средних, не доверительный интервал. '
               '100% — один сохранённый результат пяти моделей; его не считаем тремя повторами.')
    delta = (points[-1]['validation_accuracy_mean'] - points[0]['validation_accuracy_mean']) * 100
    st.caption(f'Изменение средней проверки от 25% до 100%: {delta:+.2f} п.п. '
               'Это измерение на имеющихся матчах, а не прогноз того, сколько данных нужно для 80%.')

    st.markdown('**2. Помогает ли высота игроков**')
    variants = report['variants']
    st.caption('Сравниваем 136 исходных признаков и 159 признаков с высотой. '
               'Те же параметры, 56 обучающих демо и все исходные состояния, включая начало раунда.')
    st.markdown(f"**По OOF выбрана версия: {variants[report['selected_variant']]['label']}.**")
    control = st.radio('Контроль для проверки высоты', list(COHORTS), horizontal=True, key='height_control')
    records = report[COHORTS[control]]
    rows = []
    for key in ORDER:
        train, oof, score = report['train_models'][key], report['oof_models'][key], records[key]
        rows.append({'Версия HGB': variants[key]['label'], 'Признаков': variants[key]['feature_count'],
                     'На обучении, %': train['accuracy'] * 100, 'OOF, %': oof['accuracy'] * 100,
                     'Разрыв, п.п.': (train['accuracy'] - oof['accuracy']) * 100,
                     'Контроль, %': score['accuracy'] * 100, 'Brier ↓': score['brier'],
                     'Brier по раундам ↓': score['round_weighted_brier']})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch', column_config={
        name: st.column_config.NumberColumn(format='%.5f' if 'Brier' in name else '%.2f')
        for name in rows[0] if name not in ['Версия HGB', 'Признаков']})
    changes = {section: 100 * (report[section]['height']['accuracy'] - report[section]['baseline']['accuracy'])
               for section in ['oof_models', 'monitoring9_models', 'models']}
    st.caption(f"Изменение accuracy с высотой: OOF {changes['oof_models']:+.2f} п.п.; "
               f"контроль 9 {changes['monitoring9_models']:+.2f} п.п.; контроль 5 {changes['models']:+.2f} п.п. "
               'Выбор сделан по OOF; оба контроля уже использовались и не являются новым независимым тестом.')
    st.caption('Здесь «На обучении» — одна итоговая модель на всех 56 демо. '
               'На кривой выше — среднее обучения пяти моделей на меньших частях; это разные величины. '
               'Разрыв в таблице = обучение − OOF. Меньший разрыв сам по себе не доказывает улучшение прогноза.')

    with st.expander('Подробности кривой обучения и высоты', expanded=False):
        _render_details(root, report, records)


def _render_details(root, report, records):
    rows = []
    for point in report['learning_curve']['points']:
        rows.append({'Доля матчей, %': 100 * point['fraction'],
                     'Матчей для обучения, min': point['train_demos_min'],
                     'Матчей для обучения, max': point['train_demos_max'],
                     'Порядков подмножеств': point['repeats'], 'Новых обучений': point['new_fits'],
                     'Обучение, %': 100 * point['train_accuracy_mean'],
                     'Средняя проверка, %': 100 * point['validation_accuracy_mean'],
                     'Объединённый OOF, %': 100 * point['oof_accuracy_mean']})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.caption('Средняя проверка даёт пяти разбиениям равный вес. Объединённый OOF считает accuracy '
               'по всем 22 808 проверочным состояниям вместе для каждого порядка подмножеств; '
               'эти два показателя могут различаться.')
    st.markdown('**Зафиксированные параметры**')
    st.json(report['parameters'], expanded=False)
    selected = st.selectbox('Версия для подробной проверки высоты', ORDER,
                            index=ORDER.index(report['selected_variant']),
                            format_func=lambda key: report['variants'][key]['label'], key='height_detail')
    score = records[selected]
    if score.get('confusion_matrix'):
        st.markdown('**Confusion matrix** · строки — факт, столбцы — прогноз')
        st.dataframe(pd.DataFrame(score['confusion_matrix'], index=['Факт T', 'Факт CT'],
                                 columns=['Прогноз T', 'Прогноз CT']), width='stretch')
    classification = {key: value for key, value in score.get('classification_report', {}).items()
                      if isinstance(value, dict)}
    if classification:
        st.markdown('**Classification report**')
        st.dataframe(pd.DataFrame(classification).T, width='stretch')
    for filename, label in [('learning_curve.png', 'Скачать кривую обучения (PNG)'),
                            ('height_comparison.png', 'Скачать сравнение высоты (PNG)')]:
        path = Path(root) / EXPERIMENT_PATH / filename
        if path.is_file():
            st.download_button(label, path.read_bytes(), file_name=filename, mime='image/png')
