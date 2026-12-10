"""Evaluate frozen HGB feature variants on reused controls and append history."""

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_stage_holdout import detailed_metrics
from record_experiment_history import make_run, plot_history, run_identity
from train_interaction_hgb import (ROOT, DATA, OUT, OLD, ARCHIVE, ORDER, LABELS, ALGORITHM,
                                   assert_inputs, assert_preserved, load_data)
from tuning_common import METADATA, digest, read_json, write_json, prediction_rows


def phase_metrics(frame, probability):
    from tuning_common import evaluate, round_weights
    return {label: evaluate(frame.loc[mask, 'ct_win'], probability[mask], round_weights(frame.loc[mask]))
            for label, mask in [('0–20 с', frame.elapsed.le(20)),
                                ('20–40 с', frame.elapsed.gt(20) & frame.elapsed.le(40)),
                                ('40–60 с', frame.elapsed.gt(40) & frame.elapsed.le(60)),
                                ('60–90 с', frame.elapsed.gt(60) & frame.elapsed.le(90)),
                                ('90+ с', frame.elapsed.gt(90))] if mask.any()}


def score(frame, probability):
    return {'algorithm': ALGORITHM, **detailed_metrics(frame, probability),
            'time_phases': phase_metrics(frame, probability)}


def plot_comparison(report):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
    labels = ['136 признаков', '+ взаимодействия', '+ движение 5/10 с']
    for ax, field, title in zip(axes, ['oof_models', 'monitoring9_models', 'models'],
                                ['OOF · 56 обучающих матчей', '9 контрольных матчей', '5 контрольных матчей']):
        values = [100 * report[field][variant]['accuracy'] for variant in ORDER]
        bars = ax.bar(range(3), values, color=['#94a3b8', '#38bdf8', '#34d399'], width=.6)
        ax.bar_label(bars, labels=[f'{v:.2f}%' for v in values], padding=4)
        ax.set(xticks=range(3), xticklabels=labels, ylim=(0, 100), title=title)
        ax.tick_params(axis='x', labelrotation=18, labelsize=9)
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Accuracy, %')
    fig.suptitle('HGB: одинаковые параметры и разбиения, разные признаки', fontsize=15)
    fig.text(.5, .035, 'OOF используется для выбора версии. Оба контрольных набора уже просматривались.\n'
             'Старые результаты сохранены; новый независимый тест не проводился.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .12, 1, .94))
    fig.savefig(OUT / 'comparison.png', dpi=170)
    plt.close(fig)


def record_history():
    archived = read_json(ARCHIVE / 'experiment_history.json')
    history = read_json(ROOT / 'experiment_history.json')
    if history['runs'][:len(archived['runs'])] != archived['runs']:
        raise ValueError('Earlier history entries changed')
    for run in history['runs']:
        if run['id'] != run_identity(run):
            raise ValueError('Invalid earlier history identity')
    for variant in ORDER[1:]:
        path = OUT / variant / 'position_model_metrics.json'
        run = make_run(path, LABELS[variant], 2, 5, include_source_hash=True)
        if run['id'] not in {item['id'] for item in history['runs']}:
            history['runs'].append(run)
    write_json(ROOT / 'experiment_history.json', history)
    plot_history(history)
    return len(history['runs'])


def main():
    if (OUT / 'comparison.json').exists():
        raise ValueError('Completed comparison exists; preserve it')
    context, states, train, features, reserved = load_data()
    plan, selection = read_json(OUT / 'plan.json'), read_json(OUT / 'selection.json')
    complete = read_json(OUT / 'training_complete.json')
    plan_sha = digest(OUT / 'plan.json')
    if (plan_sha != complete['plan_sha256'] or plan_sha != selection['plan_sha256']
            or complete['monitoring_inference_performed'] or selection['monitoring_used_for_selection']):
        raise ValueError('Training/selection was not frozen before evaluation')
    for relative, expected in complete['artifacts'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Frozen training artifact changed')
    assert_inputs(plan)
    assert_preserved()
    partitions = {'monitoring9_models': states[states.split.eq('test')].reset_index(drop=True),
                  'models': states[states.split.eq('holdout')].reset_index(drop=True)}
    metrics = {name: {} for name in partitions}
    previous = read_json(OLD / 'monitoring_evaluation.json')
    for field, frame in partitions.items():
        saved = pd.read_parquet(OLD / ('test_predictions.parquet' if field == 'monitoring9_models'
                                       else 'reused5_predictions.parquet'))
        pd.testing.assert_frame_equal(saved[METADATA], frame[METADATA], check_exact=True)
        metrics[field]['baseline'] = score(frame, saved.ct_probability.to_numpy())
        for metric in ['accuracy', 'brier', 'round_weighted_brier']:
            if not np.isclose(metrics[field]['baseline'][metric], previous[field]['hgb'][metric], atol=1e-14, rtol=0):
                raise ValueError('Baseline control metrics changed')
    for variant in ORDER[1:]:
        out = OUT / variant
        bundle = joblib.load(out / 'position_model.joblib')
        if bundle['features'] != features[variant] or bundle['plan_sha256'] != plan_sha:
            raise ValueError('Feature schema/plan mismatch')
        for field, frame in partitions.items():
            p = bundle['model'].predict_proba(frame[features[variant]])[:, list(bundle['model'].classes_).index(1)]
            if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
                raise ValueError('Invalid probabilities')
            metrics[field][variant] = score(frame, p)
            name = 'test_predictions.parquet' if field == 'monitoring9_models' else 'reused5_predictions.parquet'
            prediction_rows(frame, p).to_parquet(out / name, index=False)
        result = {'schema_version': 1, 'experiment': 'hgb_player_ablation', 'feature_set': variant,
                  'tuning': False, **context.counts, 'dataset_sha256': digest(DATA / 'position_states.parquet'),
                  'data_file': (DATA / 'position_states.parquet').relative_to(ROOT).as_posix(),
                  'plan_sha256': plan_sha, 'state_features': features[variant],
                  'features': {'С позициями': features[variant]}, 'holdout_reused': True,
                  'selected_parameters': plan['parameters'], 'threshold': .5,
                  'models': {'С позициями': {**metrics['monitoring9_models'][variant],
                                             'validation': selection['oof_models'][variant]}},
                  'reused5_metrics': metrics['models'][variant],
                  'evaluation': {'monitoring_used_for_selection': False, 'fresh_holdout': False},
                  'training': complete['training']}
        write_json(out / 'position_model_metrics.json', result)
    variants = {}
    for variant in ORDER:
        base = OLD if variant == 'baseline' else OUT / variant
        variants[variant] = {'label': LABELS[variant], 'feature_count': len(features[variant]),
                             'model_file': (base / 'position_model.joblib').relative_to(ROOT).as_posix(),
                             'metrics_file': (base / 'position_model_metrics.json').relative_to(ROOT).as_posix()}
    comparison = {'schema_version': 1, 'experiment': 'hgb_player_ablation', 'plan_sha256': plan_sha,
                  'variant_order': ORDER, 'variants': variants, 'parameters': plan['parameters'],
                  'counts': context.counts, 'selected_variant': selection['selected_variant'],
                  'selection_policy': plan['selection_policy'], 'oof_models': selection['oof_models'],
                  **metrics, 'threshold': .5, 'fresh_holdout': False,
                  'monitoring_used_for_selection': False, 'baseline_predictions_reused': True,
                  'parameter_search': False, 'folds': 5,
                  'limits': plan['limits']}
    context.assert_frozen()
    assert_inputs(plan)
    assert_preserved()
    plot_comparison(comparison)
    history_count = record_history()
    assert_preserved()
    comparison['history_runs'] = history_count
    # Publish the UI report last: all checkpoints, predictions, chart and history exist.
    write_json(OUT / 'comparison.json', comparison)
    print({'selected_on_oof': selection['selected_variant'], 'history_runs': history_count,
           **{field: {v: {m: metrics[field][v][m] for m in ['accuracy', 'brier']}
                      for v in ORDER} for field in partitions}}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
