"""Compare frozen Deep Sets, HGB and LR; controls never select the network."""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_stage_holdout import detailed_metrics
from record_experiment_history import make_run, plot_history, run_identity
from train_deep_sets import (ROOT, DATA, OUT, ARCHIVE, BASELINES, ORDER, LABELS,
    ALGORITHMS, load_data, assert_inputs, assert_preserved)
from tuning_common import METADATA, digest, evaluate, prediction_rows, read_json, round_weights, write_json


def phase_metrics(frame, probability):
    pre = frame.bomb_planted.eq(0).to_numpy()
    five = (frame.ct_alive.eq(5) & frame.t_alive.eq(5)).to_numpy()
    masks = {'five_v_five_preplant': pre & five, 'losses_preplant': pre & ~five, 'postplant': ~pre}
    if not np.all(sum(mask.astype(int) for mask in masks.values()) == 1):
        raise ValueError('Phases must partition every state')
    return {key: evaluate(frame.loc[mask, 'ct_win'], probability[mask], round_weights(frame.loc[mask]))
            for key, mask in masks.items()}


def plot_comparison(report):
    sections = [('oof_models', 'Проверка внутри\nобучающих матчей'),
                ('monitoring9_models', 'Контроль: 9 демо'), ('models', 'Контроль: 5 демо')]
    fig, ax = plt.subplots(figsize=(11, 5))
    colors = ['#94a3b8', '#f59e0b', '#0284c7']
    for i, key in enumerate(ORDER):
        values = [100 * report[section][key]['accuracy'] for section, _ in sections]
        bars = ax.bar(np.arange(3) + (i - 1) * .25, values, width=.24,
                      label=ALGORITHMS[key], color=colors[i])
        ax.bar_label(bars, labels=[f'{v:.2f}%' for v in values], padding=4 + i * 11, fontsize=9)
    ax.set(xticks=range(3), xticklabels=[label for _, label in sections], ylim=(0, 100),
           ylabel='Accuracy, %', title='Deep Sets: данные каждого игрока отдельно')
    ax.legend(loc='lower left')
    ax.grid(axis='y', alpha=.15)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    fig.text(.5, .025, 'Одинаковые демо и все состояния раунда. Эпохи Deep Sets выбираются внутри обучения.\n'
             'Контроли 9/5 уже просматривались; это не новый независимый тест.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .13, 1, 1))
    fig.savefig(OUT / 'comparison.png', dpi=170)
    plt.close(fig)


def append_history():
    archived = read_json(ARCHIVE / 'experiment_history.json')
    history = read_json(ROOT / 'experiment_history.json')
    if history['runs'][:len(archived['runs'])] != archived['runs']:
        raise ValueError('Earlier history entries changed')
    if not all(run['id'] == run_identity(run) for run in history['runs']):
        raise ValueError('Earlier history identities changed')
    run = make_run(OUT / 'deep_sets/position_model_metrics.json', LABELS['deep_sets'], 2, 5,
                   include_source_hash=True)
    if run['id'] not in {item['id'] for item in history['runs']}:
        history['runs'].append(run)
    if len(history['runs']) != len(archived['runs']) + 1:
        raise ValueError('Expected exactly one additional history entry')
    write_json(ROOT / 'experiment_history.json', history)
    plot_history(history)
    return len(history['runs'])


def main():
    if (OUT / 'comparison.json').exists():
        raise ValueError('Completed Deep Sets evaluation exists; preserve it')
    context, states, raw, raw_train = load_data()
    plan, selection, complete = [read_json(OUT / name) for name in
                                ['plan.json', 'selection.json', 'training_complete.json']]
    plan_sha = digest(OUT / 'plan.json')
    if (plan_sha != selection['plan_sha256'] or plan_sha != complete['plan_sha256']
            or complete['monitoring_inference_performed'] or selection['monitoring_used_for_selection']):
        raise ValueError('Training/selection must be frozen before controls')
    for path, sha in complete['artifacts'].items():
        if digest(ROOT / path) != sha:
            raise ValueError('Completed training artifact changed: ' + path)
    assert_inputs(plan, plan_sha)
    assert_preserved()
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import tensorflow as tf
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    from deep_sets import DeepSetsPredictor
    predictor = DeepSetsPredictor(OUT / 'deep_sets')
    metrics, phases, probabilities = {}, {}, {}
    cohorts = [('train_models', 'train', 'train_predictions.parquet'),
               ('oof_models', 'train', 'validation_predictions.parquet'),
               ('monitoring9_models', 'test', 'test_predictions.parquet'),
               ('models', 'holdout', 'reused5_predictions.parquet')]
    for section, split, filename in cohorts:
        indices = np.flatnonzero(states.split.eq(split).to_numpy())
        frame = states.iloc[indices].reset_index(drop=True)
        metrics[section], phases[section], probabilities[section] = {}, {}, {}
        for key in ORDER:
            if key != 'deep_sets':
                directory = OUT / 'baselines' / key if section == 'train_models' else BASELINES[key]
                saved = pd.read_parquet(directory / filename)
                pd.testing.assert_frame_equal(saved[METADATA], frame[METADATA], check_exact=True)
                p = saved.ct_probability.to_numpy()
            elif split == 'train':
                directory = OUT / 'deep_sets' if section == 'train_models' else OUT
                saved = pd.read_parquet(directory / filename)
                pd.testing.assert_frame_equal(saved[METADATA], frame[METADATA], check_exact=True)
                p = saved.ct_probability.to_numpy()
            else:
                p = predictor.predict(raw, indices=indices)
                prediction_rows(frame, p).to_parquet(OUT / 'deep_sets' / filename, index=False)
            if len(p) != len(frame) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
                raise ValueError('Invalid probability/row coverage')
            metrics[section][key] = {'algorithm': ALGORITHMS[key], **detailed_metrics(frame, p)}
            phases[section][key] = phase_metrics(frame, p)
            probabilities[section][key] = p
    for key in ORDER:
        for metric in ['accuracy', 'brier', 'round_weighted_brier']:
            if not np.isclose(metrics['oof_models'][key][metric], selection['oof_models'][key][metric], atol=1e-14, rtol=0):
                raise ValueError('OOF selection/evaluation mismatch')
    strongest = max(['hgb', 'lr'], key=lambda key: selection['oof_models'][key]['accuracy'])
    fold_deltas = []
    for spec in plan['folds']:
        indices = np.asarray(spec['validation_row_indices'])
        frame = context.train.iloc[indices].reset_index(drop=True)
        scores = {key: evaluate(frame.ct_win, probabilities['oof_models'][key][indices], round_weights(frame)) for key in ORDER}
        fold_deltas.append({'fold': spec['fold'], 'metrics': scores,
            'accuracy_delta_pp': 100 * (scores['deep_sets']['accuracy'] - scores[strongest]['accuracy']),
            'brier_delta': scores['deep_sets']['brier'] - scores[strongest]['brier']})
    gain = 100 * (metrics['oof_models']['deep_sets']['accuracy'] - metrics['oof_models'][strongest]['accuracy'])
    positive = sum(row['accuracy_delta_pp'] > 0 for row in fold_deltas)
    brier_ok = all(metrics['oof_models']['deep_sets'][name] <= metrics['oof_models'][strongest][name]
                   for name in ['brier', 'round_weighted_brier'])
    continuation = {'best_baseline': strongest, 'accuracy_gain_pp': gain,
        'positive_folds': positive, 'brier_no_worse': brier_ok,
        'passed': gain >= 1 and positive >= 3 and brier_ok,
        'interpretation': 'Predeclared practical threshold, not a statistical significance test or an80% guarantee'}
    model_metrics = {'schema_version': 1, 'experiment': 'deep_sets', 'feature_set': 'deep_sets',
        'tuning': False, **context.counts, 'dataset_sha256': digest(DATA / 'player_data.npz'),
        'data_file': (DATA / 'player_data.npz').relative_to(ROOT).as_posix(),
        'plan_sha256': plan_sha, 'holdout_reused': True, 'threshold': .5,
        'selected_for_use': selection['selected_variant'] == 'deep_sets',
        'models': {'С позициями': {**metrics['monitoring9_models']['deep_sets'],
            'validation': metrics['oof_models']['deep_sets'], 'training_metrics': metrics['train_models']['deep_sets']}},
        'reused5_metrics': metrics['models']['deep_sets'], 'training': complete['training'],
        'architecture': plan['config'], 'state_features': context.features,
        'evaluation': {'parameter_search': False, 'monitoring_used_for_selection': False, 'fresh_holdout': False}}
    write_json(OUT / 'deep_sets/position_model_metrics.json', model_metrics)
    variants = {key: {'label': LABELS[key], 'algorithm': ALGORITHMS[key],
        'model_file': ((OUT / 'deep_sets/model.keras') if key == 'deep_sets' else BASELINES[key] / 'position_model.joblib').relative_to(ROOT).as_posix(),
        'metrics_file': ((OUT / 'deep_sets') if key == 'deep_sets' else BASELINES[key]).joinpath('position_model_metrics.json').relative_to(ROOT).as_posix(),
        'state_feature_count': 136,
        'player_feature_count': complete['training']['player_input_width'] if key == 'deep_sets' else 0}
        for key in ORDER}
    report = {'schema_version': 1, 'experiment': 'deep_sets', 'plan_sha256': plan_sha,
        'variant_order': ORDER, 'variants': variants, 'counts': context.counts,
        'selected_variant': selection['selected_variant'], 'selection_policy': plan['selection_policy'],
        **metrics, 'phase_metrics': phases, 'fold_deltas': fold_deltas, 'continuation': continuation,
        'threshold': .5, 'parameter_search': False, 'monitoring_used_for_selection': False,
        'fresh_holdout': False, 'all_original_states_kept': True, 'baseline_predictions_reused': True,
        'config': plan['config'], 'training': complete['training'], 'limitations': plan['limitations']}
    assert_inputs(plan, plan_sha)
    assert_preserved()
    plot_comparison(report)
    report['history_runs'] = append_history()
    assert_preserved()
    # Publish only after the frozen models, complete metrics, figure and history exist.
    write_json(OUT / 'comparison.json', report)
    print({'status': 'EVALUATED', 'selected': report['selected_variant'],
        'accuracy': {section: {key: row['accuracy'] for key, row in metrics[section].items()} for section in metrics},
        'continuation': continuation, 'history_runs': report['history_runs']}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
