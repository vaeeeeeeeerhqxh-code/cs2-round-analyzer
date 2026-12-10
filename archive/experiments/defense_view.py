"""Three selected models and a focused defense/demo view of frozen results."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from equipment_replay import TUNED_POSITION_70, HGB_REGULARIZED_70, TUNED_MLP_70


DEFENSE_MODELS = [
    {'id': 'lr', 'label': 'Логистическая регрессия', 'short': 'LR', 'replay_key': TUNED_POSITION_70,
     'role': 'Базовая модель и основной прогноз',
     'reason': 'Лучший OOF-результат среди оставленных моделей, небольшая сложность и понятные связи признаков с прогнозом.'},
    {'id': 'hgb', 'label': 'HGB с регуляризацией', 'short': 'HGB', 'replay_key': HGB_REGULARIZED_70,
     'role': 'Нелинейная модель для таблицы',
     'reason': 'Учитывает сочетания HP, численного преимущества, экипировки и C4. Ограниченная сложность уменьшает подгонку под обучение; масштабирование не требуется.'},
    {'id': 'mlp', 'label': 'MLP', 'short': 'MLP', 'replay_key': TUNED_MLP_70,
     'role': 'Нейросеть для сравнения',
     'reason': 'Проверяет нейросетевой подход на тех же 136 признаках. По OOF почти совпадает с LR и остаётся проще сетей, обрабатывающих события или отдельных игроков.'},
]
ORDER = [item['id'] for item in DEFENSE_MODELS]
REPLAY_LABELS = {item['label']: item['replay_key'] for item in DEFENSE_MODELS}
COHORTS = {'OOF: пять разбиений': 'oof_models', '9 контрольных демо': 'monitoring9_models',
           '5 контрольных демо': 'models'}
COLORS = ['#55bfff', '#65dca8', '#bb9aff']


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_defense_results(root):
    """Use exact saved configurations, not a new selection on the controls."""
    base = Path(root) / 'data/position_dataset_70/tactical'
    tuning = _read(base / 'tuning/monitoring_evaluation.json')
    hgb = _read(base / 'hgb_regularized/comparison.json')
    selections = {'lr': _read(base / 'tuning/classic/selection.json'),
                  'mlp': _read(base / 'tuning/mlp/selection.json')}
    reports = {'lr': _read(base / 'tuning/classic/position_model_metrics.json'),
               'mlp': _read(base / 'tuning/mlp/metrics.json'),
               'hgb': _read(base / 'hgb_regularized/position_model_metrics.json')}
    if (tuning['threshold'] != .5 or hgb['threshold'] != .5
            or tuning['monitoring_used_for_selection'] or hgb['monitoring_used_for_selection']
            or tuning['fresh_holdout'] or hgb['fresh_holdout']):
        raise ValueError('Ожидаются сохранённые сравнения с порогом 0.5 и прежними контрольными матчами.')
    counts = hgb['counts']
    expected = {'train_demos': 56, 'train_states': 22808, 'test_demos': 9, 'test_states': 3948,
                'holdout_demos': 5, 'holdout_states': 2334, 'dataset_demos': 70}
    if any(counts.get(key) != value for key, value in expected.items()):
        raise ValueError('Контрольные группы изменились; сравнение нужно перепроверить.')
    if (tuning['monitoring9_states'] != 3948 or tuning['monitoring_states'] != 2334
            or any(report['train_demos'] != 56 or report['test_demos'] != 9 for report in reports.values())):
        raise ValueError('Модели должны сравниваться на одинаковых матчах.')
    results = {'oof_models': {'lr': selections['lr']['validation'],
                            'hgb': hgb['oof_models']['regularized'],
                            'mlp': selections['mlp']['validation']}}
    for section in ['monitoring9_models', 'models']:
        results[section] = {'lr': tuning[section]['tuned/classic'],
                            'hgb': hgb[section]['regularized'],
                            'mlp': tuning[section]['tuned/mlp']}
    for section, models in results.items():
        for result in models.values():
            if not all(0 <= result[name] <= 1 for name in ['accuracy', 'brier', 'round_weighted_brier']):
                raise ValueError('Недопустимая сохранённая метрика.')
    return {'counts': counts, 'reports': reports, **results}


def comparison_rows(report):
    return pd.DataFrame([{'Модель': item['label'],
        'OOF, %': 100 * report['oof_models'][item['id']]['accuracy'],
        '9 демо, %': 100 * report['monitoring9_models'][item['id']]['accuracy'],
        '5 демо, %': 100 * report['models'][item['id']]['accuracy'],
        'Brier OOF ↓': report['oof_models'][item['id']]['brier']}
        for item in DEFENSE_MODELS])


def render_defense_analysis(root):
    st.subheader('Три модели, одинаковая проверка')
    try:
        report = read_defense_results(root)
    except (OSError, ValueError, KeyError) as error:
        st.error(f'Не удалось открыть сохранённое сравнение: {error}')
        return
    a, b, c = st.columns(3)
    a.metric('Демо Mirage', '70')
    b.metric('Состояний раунда', '29 090')
    c.metric('Признаков', '136')
    st.caption('56 демо для обучения; 9 и 5 для контроля. Разделение по целым демкам, '
               'включая ранние состояния 5v5. Каждый OOF-прогноз получен без обучения на его демке.')
    st.dataframe(comparison_rows(report), hide_index=True, width='stretch', column_config={
        'OOF, %': st.column_config.NumberColumn(format='%.2f'),
        '9 демо, %': st.column_config.NumberColumn(format='%.2f'),
        '5 демо, %': st.column_config.NumberColumn(format='%.2f'),
        'Brier OOF ↓': st.column_config.NumberColumn(format='%.5f')})
    st.caption('OOF использован для подбора параметров. Контроли уже просматривались: '
               'это сохранённое исследовательское сравнение, а не новый независимый тест. '
               'По OOF основной моделью выбрана логистическая регрессия.')
    control = st.radio('Набор для подробностей', list(COHORTS), index=1, horizontal=True, key='defense_control')
    section = COHORTS[control]
    records = report[section]
    rows = [{'Модель': item['label'], 'Accuracy, %': 100 * records[item['id']]['accuracy'],
             'Brier': records[item['id']]['brier']} for item in DEFENSE_MODELS]
    chart = alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X('Модель:N', sort=[item['label'] for item in DEFENSE_MODELS], axis=alt.Axis(labelAngle=0), title=None),
        y=alt.Y('Accuracy, %:Q', scale=alt.Scale(domain=[0, 100])),
        color=alt.Color('Модель:N', scale=alt.Scale(domain=[item['label'] for item in DEFENSE_MODELS], range=COLORS), legend=None),
        tooltip=['Модель', alt.Tooltip('Accuracy, %:Q', format='.2f'), alt.Tooltip('Brier:Q', format='.5f')]
    ).properties(height=250)
    st.altair_chart(chart, width='stretch')
    st.caption('Accuracy — доля правильно предсказанных состояний. Brier оценивает ошибку вероятностей: меньше — лучше. '
               'Вероятность 70% не означает гарантированную победу; кадры одного раунда зависимы.')
    with st.expander('Почему выбраны эти модели'):
        for item in DEFENSE_MODELS:
            st.markdown(f"**{item['label']}: {item['role']}.** {item['reason']}")
        st.caption('Модели выбраны для компактного сравнения разных подходов. '
                   'Остальные обученные варианты и отрицательные результаты сохранены в архиве.')
    with st.expander('Ошибки, classification report и параметры'):
        key = st.selectbox('Модель для подробностей', ORDER,
                           format_func=lambda value: next(item['label'] for item in DEFENSE_MODELS if item['id'] == value),
                           key='defense_detail_model')
        score = records[key]
        st.markdown('**Confusion matrix** — строки: факт, столбцы: прогноз')
        st.dataframe(pd.DataFrame(score['confusion_matrix'], index=['Факт T', 'Факт CT'],
                                  columns=['Прогноз T', 'Прогноз CT']), width='stretch')
        st.markdown('**Classification report**')
        st.dataframe(pd.DataFrame({name: value for name, value in score['classification_report'].items()
                                   if isinstance(value, dict)}).T, width='stretch')
        params = report['reports'][key].get('selected_parameters', {})
        if params:
            st.markdown('**Сохранённые параметры**')
            st.dataframe(pd.DataFrame([{'Параметр': name, 'Значение': json.dumps(value, ensure_ascii=False)}
                                       for name, value in params.items()]), hide_index=True, width='stretch')
        st.caption('Наиболее сложны ситуации 5v5 до установки C4. После контактов и установки информации больше. '
                   'Общая accuracy включает все состояния; поздние фазы не выдаются за результат всего раунда.')
    with st.expander('Архив исследований и история'):
        if st.checkbox('Открыть предыдущие эксперименты', key='defense_archive'):
            from compact_analysis_view import render_compact_analysis
            render_compact_analysis(root)
        else:
            history = _read(Path(root) / 'experiment_history.json')
            st.caption(f"Сохранено {len(history['runs'])} запусков: рост данных, GRU, Deep Sets, высота, движение, "
                       'подбор параметров и разбор ошибок. Исходные результаты не заменены.')


def render_about(root):
    st.subheader('CS2 Round Analyzer')
    st.markdown('**Задача:** оценивать вероятность победы CT по текущему состоянию раунда и '
                'помогать находить эпизоды для разбора записанного матча.')
    left, right = st.columns(2, gap='large')
    with left:
        st.markdown('**Кому полезен**')
        st.markdown('- Игроку — быстро находить потерянное преимущество.\n'
                    '- Тренеру — выбирать раунды и моменты для обсуждения.\n'
                    '- Аналитику — сопоставлять позиции, ресурсы и изменение оценки.')
        st.markdown('**Путь данных**')
        st.markdown('Демка `.dem` → состояния и события → 136 признаков → сохранённая модель → '
                    'вероятность и повтор на карте.')
    with right:
        st.markdown('**Данные проекта**')
        st.markdown('70 демо Mirage, 1 613 раундов, 29 090 состояний. Снимки для обучения через 5 секунд. '
                    'Разбиение: 56 обучающих, 9 и 5 контрольных демо.')
        st.markdown('**Границы применения**')
        st.markdown('Офлайн-анализ с информацией наблюдателя о двух сторонах. '
                    'Модель не моделирует стены и видимость и не гарантирует исход. '
                    'Изменение вероятности рядом с событием не доказывает причинный эффект этого события.')
    st.markdown('**Как показать за две минуты**')
    st.markdown('1. Откройте «Повтор матча» и демонстрационный раунд Aurora — Spirit.\n'
                '2. Покажите начальный прогноз, проигрывание и «Самый большой сдвиг».\n'
                '3. Перейдите к концу раунда и сопоставьте прогноз с фактом.\n'
                '4. В «Анализе модели» покажите одинаковые наборы проверки и ошибки трёх моделей.')
    st.markdown('[Исходный код и инструкция](https://github.com/vaeeeeeeeerhqxh-code/cs2-round-analyzer)')
    st.caption('Авторы: Койшыман Нурдаулет и Мукашев Аядиль. Группа ВТ-24-А. '
               'Полный источник каждой демки и условия экспериментов сохранены в документации проекта.')
