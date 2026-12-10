"""Score the frozen best-new regularized HGB and preserve the original scores."""

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_stage_holdout import detailed_metrics
from record_experiment_history import make_run, run_identity, plot_history
from train_hgb_regularized import (ROOT, OLD, OUT, ARCHIVE, DIAG, ALGORITHM,
                                   assert_preserved, assert_inputs)
from tuning_common import METADATA, digest, read_json, write_json, load_context, prediction_rows


def plot(report):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    groups = [('train_models', 'Обучение'), ('oof_models', 'OOF'),
              ('monitoring9_models', 'Контроль 9'), ('models', 'Контроль 5')]
    colors = {'baseline': '#94a3b8', 'regularized': '#38bdf8'}
    for number, variant in enumerate(['baseline', 'regularized']):
        values = [100 * report[key][variant]['accuracy'] for key, _ in groups]
        bars = axes[0].bar(np.arange(4) + (number - .5) * .33, values, width=.32,
                           color=colors[variant], label=report['variants'][variant]['label'])
        axes[0].bar_label(bars, labels=[f'{v:.2f}%' for v in values],
                          padding=4 + number * 13, fontsize=8)
    axes[0].set(xticks=range(4), xticklabels=[label for _, label in groups], ylim=(0, 100), ylabel='Accuracy, %')
    axes[0].legend(loc='lower left')
    axes[0].set_title('Сравнение на тех же матчах и 136 признаках')
    gaps = [100 * (report['train_models'][v]['accuracy'] - report['oof_models'][v]['accuracy']) for v in colors]
    bars = axes[1].bar(['До', 'Регуляризация'], gaps, color=list(colors.values()), width=.5)
    axes[1].bar_label(bars, labels=[f'{v:.2f} п.п.' for v in gaps], padding=4)
    axes[1].set(ylabel='Обучение − OOF, процентные пункты', ylim=(min(0, min(gaps) - 1), max(gaps) * 1.3),
                title='Разрыв обучения и проверки')
    for ax in axes:
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Попытка уменьшить переобучение HGB', fontsize=16)
    fig.text(.5, .025, 'Выбор только по OOF; меньший разрыв сам по себе не означает лучшую модель.\n'
             'Оба контрольных набора уже использовались. Все исходные кадры сохранены.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .11, 1, .94))
    fig.savefig(OUT / 'comparison.png', dpi=170)
    plt.close(fig)


def append_history():
    archived = read_json(ARCHIVE / 'experiment_history.json')
    history = read_json(ROOT / 'experiment_history.json')
    if history['runs'][:len(archived['runs'])] != archived['runs']:
        raise ValueError('Earlier history entries changed')
    if not all(run['id'] == run_identity(run) for run in history['runs']):
        raise ValueError('Historical result identity changed')
    run = make_run(OUT / 'position_model_metrics.json', 'HGB · регуляризация против переобучения',
                   2, 5, include_source_hash=True)
    if run['id'] not in {row['id'] for row in history['runs']}:
        history['runs'].append(run)
    write_json(ROOT / 'experiment_history.json', history)
    plot_history(history)
    return len(history['runs'])


def main():
    if (OUT / 'comparison.json').exists():
        raise ValueError('Completed evaluation exists; preserve it')
    context = load_context()
    plan, complete, selection = [read_json(OUT / name) for name in ['plan.json', 'training_complete.json', 'selection.json']]
    plan_sha = digest(OUT / 'plan.json')
    if (plan_sha != complete['plan_sha256'] or plan_sha != selection['plan_sha256']
            or complete['monitoring_inference_performed'] or selection['monitoring_used_for_selection']):
        raise ValueError('Training/selection must be frozen before control inference')
    for relative, expected in complete['artifacts'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Frozen training artifact changed: ' + relative)
    assert_preserved()
    assert_inputs(plan)
    bundle = joblib.load(OUT / 'position_model.joblib')
    best_new = selection['best_new_candidate']
    if bundle['features'] != context.features or bundle['selected_candidate'] != best_new or bundle['plan_sha256'] != plan_sha:
        raise ValueError('Frozen best-new model differs')
    states = pd.read_parquet(context.states_path)
    previous = read_json(OLD / 'monitoring_evaluation.json')
    results = {}
    for split, section, filename in [('test', 'monitoring9_models', 'test_predictions.parquet'),
                                      ('holdout', 'models', 'reused5_predictions.parquet')]:
        frame = states[states.split.eq(split)].reset_index(drop=True)
        baseline = pd.read_parquet(OLD / filename)
        pd.testing.assert_frame_equal(baseline[METADATA], frame[METADATA], check_exact=True)
        old_metrics = {'algorithm': ALGORITHM, **detailed_metrics(frame, baseline.ct_probability.to_numpy())}
        for metric in ['accuracy', 'brier', 'round_weighted_brier']:
            if not np.isclose(old_metrics[metric], previous[section]['hgb'][metric], rtol=0, atol=1e-14):
                raise ValueError('Baseline metrics differ')
        probability = bundle['model'].predict_proba(frame[context.features])[:, list(bundle['model'].classes_).index(1)]
        new_metrics = {'algorithm': ALGORITHM, **detailed_metrics(frame, probability)}
        prediction_rows(frame, probability).to_parquet(OUT / filename, index=False)
        results[section] = {'baseline': old_metrics, 'regularized': new_metrics}
    validation = selection['validation_candidates'][best_new]
    train_new = read_json(OUT / 'train_metrics.json')
    train_old = read_json(DIAG / 'train_validation.json')['models']['baseline']['final_train']
    model_report = {'schema_version': 1, 'experiment': 'hgb_regularization', 'feature_set': 'tactical',
        'tuning': True, 'plan_sha256': plan_sha, **context.hashes, **context.counts,
        'features': {'С позициями': context.features}, 'state_features': context.features,
        'selected_candidate': best_new, 'selected_parameters': selection['selected_parameters'],
        'selected_for_use': selection['selected_variant'] == 'regularized',
        'validation_candidates': selection['validation_candidates'],
        'models': {'С позициями': {**results['monitoring9_models']['regularized'], 'validation': validation,
                                   'training_metrics': train_new}},
        'reused5_metrics': results['models']['regularized'], 'holdout_reused': True,
        'reserved_holdout': context.reserved, 'training': complete['training'],
        'threshold': .5, 'evaluation': {'monitoring_used_for_selection': False, 'fresh_holdout': False},
        'data_file': context.states_path.relative_to(ROOT).as_posix()}
    write_json(OUT / 'position_model_metrics.json', model_report)
    variants = {}
    for variant, directory, label, parameters in [
        ('baseline', OLD, 'HGB · до регуляризации', plan['baseline_parameters']),
        ('regularized', OUT, 'HGB · регуляризация', selection['selected_parameters'])]:
        variants[variant] = {'label': label, 'feature_count': len(context.features), 'parameters': parameters,
            'model_file': (directory / 'position_model.joblib').relative_to(ROOT).as_posix(),
            'metrics_file': (directory / 'position_model_metrics.json').relative_to(ROOT).as_posix()}
    report = {'schema_version': 1, 'experiment': 'hgb_regularization', 'plan_sha256': plan_sha,
        'variant_order': ['baseline', 'regularized'], 'variants': variants, 'counts': context.counts,
        'selected_candidate': selection['selected_candidate'], 'selected_variant': selection['selected_variant'],
        'best_new_candidate': best_new, 'selection_policy': plan['selection_policy'],
        'train_models': {'baseline': train_old, 'regularized': train_new},
        'oof_models': {'baseline': selection['validation_candidates']['baseline'], 'regularized': validation},
        **results, 'threshold': .5, 'monitoring_used_for_selection': False, 'fresh_holdout': False,
        'baseline_predictions_reused': True, 'features_unchanged': True, 'all_original_states_kept': True,
        'training': complete['training'], 'gap_used_for_selection': False}
    assert_inputs(plan)
    assert_preserved()
    plot(report)
    report['history_runs'] = append_history()
    assert_preserved()
    write_json(OUT / 'comparison.json', report)
    print({'selected': selection['selected_candidate'], 'best_new': best_new,
           'history_runs': report['history_runs'],
           'accuracy': {key: {v: score['accuracy'] for v, score in report[key].items()}
                        for key in ['train_models', 'oof_models', 'monitoring9_models', 'models']}}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
