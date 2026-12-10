"""Evaluate the frozen height ablation and publish the two separate experiments."""

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_stage_holdout import detailed_metrics
from record_experiment_history import make_run, plot_history, run_identity
from train_hgb_learning_height import (ROOT, DATA, OUT, OLD, ARCHIVE, ORDER, LABELS,
    ALGORITHM, load_data, assert_inputs, assert_preserved)
from tuning_common import METADATA, digest, prediction_rows, read_json, write_json


def plot_learning_curve(curve):
    points = curve['points']
    x = [100 * p['fraction'] for p in points]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, title in zip(axes, ['accuracy', 'brier'], ['Accuracy ↑', 'Brier ↓']):
        multiplier = 100 if metric == 'accuracy' else 1
        for side, label, color in [('train', 'Обучение', '#94a3b8'),
                                   ('validation', 'Проверка по целым матчам', '#0284c7')]:
            y = [multiplier * p[f'{side}_{metric}_mean'] for p in points]
            lo = [multiplier * p[f'{side}_{metric}_min'] for p in points]
            hi = [multiplier * p[f'{side}_{metric}_max'] for p in points]
            ax.plot(x, y, marker='o', label=label, color=color)
            ax.fill_between(x, lo, hi, color=color, alpha=.18)
            for px, py in zip(x, y):
                ax.annotate(f'{py:.2f}' if metric == 'accuracy' else f'{py:.3f}', (px, py),
                    xytext=(0, 9 if side == 'train' else -16), textcoords='offset points',
                    ha='center', fontsize=8)
        ax.set(xticks=x, xlabel='Доля матчей обучающей части, %', title=title)
        if metric == 'accuracy':
            ax.set(ylim=(0, 100), ylabel='Верных прогнозов, %')
        else:
            ax.set_ylim(bottom=0)
        ax.grid(alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(loc='lower left')
    fig.suptitle('HGB136: помогает ли больше обучающих матчей?', fontsize=16)
    fig.text(.5, .035, 'Средние пяти разбиений; полоса — диапазон трёх порядков выбора матчей, не доверительный интервал.\n'
             '100%: один общий результат пяти прежних моделей. Контрольные 9/5 демо не использованы.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .13, 1, .94))
    fig.savefig(OUT / 'learning_curve.png', dpi=170)
    plt.close(fig)


def plot_height(report):
    groups = [('train_models', 'Обучение'), ('oof_models', 'OOF'),
              ('monitoring9_models', 'Контроль 9'), ('models', 'Контроль 5')]
    fig, ax = plt.subplots(figsize=(10, 5))
    for number, key in enumerate(ORDER):
        values = [100 * report[section][key]['accuracy'] for section, _ in groups]
        bars = ax.bar(np.arange(4) + (number - .5) * .34, values, width=.33,
            label=LABELS[key], color=['#94a3b8', '#38bdf8'][number])
        ax.bar_label(bars, labels=[f'{v:.2f}%' for v in values], padding=4 + 13 * number, fontsize=9)
    ax.set(xticks=range(4), xticklabels=[label for _, label in groups],
        ylim=(0, 100), ylabel='Accuracy, %', title='Добавление высоты: 136 → 159 признаков')
    ax.legend(loc='lower left')
    ax.grid(axis='y', alpha=.15)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    fig.text(.5, .035, 'Одинаковые параметры, матчи, веса и порог. Выбор только по OOF.\n'
        'Контроли 9/5 уже использовались; это не новый независимый тест.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .13, 1, 1))
    fig.savefig(OUT / 'height_comparison.png', dpi=170)
    plt.close(fig)


def append_history():
    archived = read_json(ARCHIVE / 'experiment_history.json')
    history = read_json(ROOT / 'experiment_history.json')
    if history['runs'][:len(archived['runs'])] != archived['runs']:
        raise ValueError('Earlier history entries changed')
    if not all(row['id'] == run_identity(row) for row in history['runs']):
        raise ValueError('Earlier history identity changed')
    run = make_run(OUT / 'height/position_model_metrics.json', LABELS['height'], 2, 5,
                   include_source_hash=True)
    if run['id'] not in {row['id'] for row in history['runs']}:
        history['runs'].append(run)
    write_json(ROOT / 'experiment_history.json', history)
    plot_history(history)
    return len(history['runs'])


def main():
    if (OUT / 'comparison.json').exists():
        raise ValueError('Completed comparison exists; preserve it')
    context, states, train, features = load_data()
    plan, selection, complete = [read_json(OUT / name) for name in
                                ['plan.json', 'selection.json', 'training_complete.json']]
    plan_sha = digest(OUT / 'plan.json')
    if (plan_sha != selection['plan_sha256'] or plan_sha != complete['plan_sha256']
            or complete['monitoring_inference_performed'] or selection['monitoring_used_for_selection']):
        raise ValueError('Training must be frozen before either control')
    for relative, expected in complete['artifacts'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Frozen checkpoint changed: ' + relative)
    assert_inputs(plan, plan_sha)
    assert_preserved()
    curve = read_json(OUT / 'curve/report.json')
    bundle = joblib.load(OUT / 'height/position_model.joblib')
    if bundle['features'] != features['height'] or bundle['plan_sha256'] != plan_sha:
        raise ValueError('Frozen height model/schema differs')
    previous = read_json(OLD / 'monitoring_evaluation.json')
    metrics = {}
    for split, section, filename in [('test', 'monitoring9_models', 'test_predictions.parquet'),
                                     ('holdout', 'models', 'reused5_predictions.parquet')]:
        frame = states[states.split.eq(split)].reset_index(drop=True)
        baseline = pd.read_parquet(OLD / filename)
        pd.testing.assert_frame_equal(baseline[METADATA], frame[METADATA], check_exact=True)
        old_metrics = {'algorithm': ALGORITHM, **detailed_metrics(frame, baseline.ct_probability.to_numpy())}
        for key in ['accuracy', 'brier', 'round_weighted_brier']:
            if not np.isclose(old_metrics[key], previous[section]['hgb'][key], rtol=0, atol=1e-14):
                raise ValueError('Old control metrics changed')
        p = bundle['model'].predict_proba(frame[features['height']])[:, 1]
        prediction_rows(frame, p).to_parquet(OUT / 'height' / filename, index=False)
        metrics[section] = {'baseline': old_metrics,
                           'height': {'algorithm': ALGORITHM, **detailed_metrics(frame, p)}}
    train_metrics = {'baseline': read_json(ROOT / 'reports/2026-12-06/hgb_diagnostics/train_validation.json')['models']['baseline']['final_train'],
                     'height': read_json(OUT / 'height/train_metrics.json')}
    model_report = {'schema_version': 1, 'experiment': 'hgb_learning_height', 'feature_set': 'height',
        'tuning': False, **context.counts, 'dataset_sha256': digest(DATA / 'position_states.parquet'),
        'data_file': (DATA / 'position_states.parquet').relative_to(ROOT).as_posix(),
        'plan_sha256': plan_sha, 'state_features': features['height'],
        'features': {'С позициями': features['height']}, 'holdout_reused': True,
        'selected_for_use': selection['selected_variant'] == 'height',
        'selected_parameters': plan['parameters'], 'threshold': .5,
        'models': {'С позициями': {**metrics['monitoring9_models']['height'],
            'validation': selection['oof_models']['height'], 'training_metrics': train_metrics['height']}},
        'reused5_metrics': metrics['models']['height'], 'training': complete['training'],
        'evaluation': {'parameter_search': False, 'monitoring_used_for_selection': False, 'fresh_holdout': False}}
    write_json(OUT / 'height/position_model_metrics.json', model_report)
    variants = {}
    for key in ORDER:
        directory = OLD if key == 'baseline' else OUT / 'height'
        variants[key] = {'label': LABELS[key], 'feature_count': len(features[key]),
            'model_file': (directory / 'position_model.joblib').relative_to(ROOT).as_posix(),
            'metrics_file': (directory / 'position_model_metrics.json').relative_to(ROOT).as_posix()}
    full_folds = next(r for r in curve['runs'] if r['fraction'] == 1)['folds']
    fold_deltas = [{'fold': old['fold'],
                   'accuracy_delta_pp': 100 * (new['validation']['accuracy'] - old['validation']['accuracy']),
                   'brier_delta': new['validation']['brier'] - old['validation']['brier']}
                  for old, new in zip(full_folds, selection['height_folds'])]
    report = {'schema_version': 1, 'experiment': 'hgb_learning_height', 'plan_sha256': plan_sha,
        'variant_order': ORDER, 'variants': variants, 'parameters': plan['parameters'],
        'counts': context.counts, 'selected_variant': selection['selected_variant'],
        'selection_policy': plan['selection_policy'], 'train_models': train_metrics,
        'oof_models': selection['oof_models'], **metrics, 'threshold': .5,
        'parameter_search': False, 'monitoring_used_for_selection': False, 'fresh_holdout': False,
        'baseline_predictions_reused': True, 'all_original_states_kept': True,
        'learning_curve': curve, 'height_fold_deltas': fold_deltas,
        'training': complete['training'], 'limitations': plan['limitations']}
    context.assert_frozen()
    assert_inputs(plan, plan_sha)
    assert_preserved()
    plot_learning_curve(curve)
    plot_height(report)
    report['history_runs'] = append_history()
    assert_preserved()
    # Publish last, after the complete experiment and its preserved history exist.
    write_json(OUT / 'comparison.json', report)
    print({'selected': report['selected_variant'], 'history_runs': report['history_runs'],
        'accuracy': {section: {key: value['accuracy'] for key, value in report[section].items()}
                     for section in ['train_models', 'oof_models', 'monitoring9_models', 'models']},
        'curve_oof': [(p['fraction'], p['oof_accuracy_mean']) for p in curve['points']]}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
