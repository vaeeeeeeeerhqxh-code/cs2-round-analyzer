"""Read-only model diagnosis: resubstitution, grouped OOF, reused controls.

No fitting, parameter selection or model/history changes. Outputs live in a
separate diagnostic folder; confidence/phase slices are descriptive only.
"""

from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from train_interaction_hgb import (ROOT, DATA, OUT as ABLATION, OLD, ORDER, LABELS,
                                   assert_preserved, assert_inputs, load_data)
from tuning_common import METADATA, digest, evaluate, read_json, write_json, round_weights, prediction_rows

OUT = ROOT / 'reports/2026-12-06/hgb_diagnostics'


def freeze_sources():
    sources = dict(read_json(ABLATION / 'baseline_preservation.json')['artifacts'])
    for folder in [DATA, OLD]:
        for path in folder.rglob('*'):
            if path.is_file():
                sources[path.relative_to(ROOT).as_posix()] = digest(path)
    for name in ['experiment_history.json', 'experiment_history.png',
                 'data/position_dataset_70/events/events.parquet',
                 'data/position_dataset_70/equipment/player_equipment.parquet']:
        sources[name] = digest(ROOT / name)
    return sources


def metric(frame, probability):
    return evaluate(frame.ct_win, probability, round_weights(frame)) if len(frame) else None


def slices(frame, probability):
    probability = np.asarray(probability)
    correct = (probability >= .5) == frame.ct_win.to_numpy()
    confidence = np.maximum(probability, 1 - probability)
    masks = {'0–20 с': frame.elapsed.le(20), '20–40 с': frame.elapsed.gt(20) & frame.elapsed.le(40),
             '40–60 с': frame.elapsed.gt(40) & frame.elapsed.le(60),
             '60–90 с': frame.elapsed.gt(60) & frame.elapsed.le(90), '90+ с': frame.elapsed.gt(90),
             '5v5': frame.ct_alive.eq(5) & frame.t_alive.eq(5),
             'not5v5': ~(frame.ct_alive.eq(5) & frame.t_alive.eq(5)),
             'postplant': frame.c4_planted.eq(1), 'preplant': frame.c4_planted.eq(0)}
    phases = {name: {'metrics': metric(frame.loc[mask], probability[mask]), 'states': int(mask.sum()),
                     'coverage': float(mask.mean()), 'wrong_states': int((~correct & mask).sum())}
              for name, mask in masks.items()}
    selected = {}
    for threshold in [.8, .9]:
        mask = confidence >= threshold
        selected[str(threshold)] = {'metrics': metric(frame.loc[mask], probability[mask]),
            'states': int(mask.sum()), 'coverage': float(mask.mean()),
            'wrong_states': int((mask & ~correct).sum()),
            'mean_confidence': float(confidence[mask].mean()) if mask.any() else None,
            'rounds': len(frame.loc[mask, ['demo_sha256', 'round']].drop_duplicates())}
    bins = []
    for low in np.arange(0, 1, .1):
        high = round(float(low + .1), 1)
        mask = (probability >= low) & ((probability < high) if high < 1 else (probability <= 1))
        bins.append({'low': float(low), 'high': high, 'states': int(mask.sum()),
                     'mean_probability': float(probability[mask].mean()) if mask.any() else None,
                     'observed_ct_win_frequency': float(frame.loc[mask, 'ct_win'].mean()) if mask.any() else None})
    return {'phases': phases, 'confidence': selected, 'calibration_bins': bins}


def predict(model, frame, features):
    return model.predict_proba(frame[features])[:, list(model.classes_).index(1)]


def plot(report):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = ['#94a3b8', '#38bdf8', '#34d399']
    for i, variant in enumerate(ORDER):
        row = report['models'][variant]
        values = [100 * row[key]['accuracy'] for key in ['final_train', 'oof', 'monitoring9', 'reused5']]
        bars = axes[0].bar(np.arange(4) + (i - 1) * .24, values, width=.23, color=colors[i],
                           label=f"{row['feature_count']} признаков")
        axes[0].bar_label(bars, labels=[f'{v:.1f}' for v in values], fontsize=8, padding=3)
    axes[0].set(xticks=range(4), xticklabels=['На обучении', 'OOF', 'Контроль 9', 'Контроль 5'],
                ylim=(0, 100), ylabel='Accuracy, %', title='Обучающие примеры и новые для модели матчи')
    axes[0].legend(loc='lower left')
    rows = report['complexity']
    axes[1].plot([r['max_leaf_nodes'] for r in rows], [100 * r['fold_train_accuracy_mean'] for r in rows],
                 '-o', label='Обучение внутри пяти разбиений', color='#38bdf8')
    axes[1].plot([r['max_leaf_nodes'] for r in rows], [100 * r['oof_accuracy'] for r in rows],
                 '-o', label='OOF', color='#f59e0b')
    axes[1].set(xticks=[7, 15, 31], ylim=(0, 100), xlabel='Максимум листьев в дереве',
                title='Уже обученные HGB136: влияние сложности')
    axes[1].legend(loc='lower left')
    for ax in axes:
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Диагностика без нового обучения', fontsize=16)
    fig.text(.5, .025, 'На обучении — оценка знакомых модели данных, не качество переноса. OOF участвовал в выборе модели.\n'
             'Контрольные 9 и 5 матчей уже просматривались; кадры одного раунда зависимы.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .10, 1, .94))
    fig.savefig(OUT / 'train_validation.png', dpi=170)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'train_validation.json').exists():
        raise ValueError('Completed diagnostic exists; preserve it')
    context, states, train, features, _ = load_data()
    assert_preserved()
    assert_inputs(read_json(ABLATION / 'plan.json'))
    sources = freeze_sources()
    write_json(OUT / 'preservation.json', sources)
    old_selection = read_json(OLD / 'selection.json')
    model_reports, train_predictions = {}, []
    controls = {key: states[states.split.eq(split)].reset_index(drop=True)
                for key, split in [('monitoring9', 'test'), ('reused5', 'holdout')]}
    for variant in ORDER:
        directory = OLD if variant == 'baseline' else ABLATION / variant
        bundle = joblib.load(directory / 'position_model.joblib')
        if bundle['features'] != features[variant]:
            raise ValueError('Feature schema mismatch')
        p_train = predict(bundle['model'], train, features[variant])
        saved = prediction_rows(train, p_train)
        saved['variant'] = variant
        train_predictions.append(saved)
        oof = pd.read_parquet(directory / 'validation_predictions.parquet')
        pd.testing.assert_frame_equal(oof[METADATA], train[METADATA], check_exact=True)
        probabilities = {'final_train': p_train, 'oof': oof.ct_probability.to_numpy()}
        frames = {'final_train': train, 'oof': train, **controls}
        for key, filename in [('monitoring9', 'test_predictions.parquet'), ('reused5', 'reused5_predictions.parquet')]:
            saved = pd.read_parquet(directory / filename)
            pd.testing.assert_frame_equal(saved[METADATA], frames[key][METADATA], check_exact=True)
            probabilities[key] = saved.ct_probability.to_numpy()
        folds = []
        for number, (fit, val) in enumerate(context.splits(), 1):
            folder = (OLD / 'candidates' / old_selection['selected_candidate'] / f'fold_{number}'
                      if variant == 'baseline' else directory / f'fold_{number}')
            model = joblib.load(folder / 'model.joblib')
            train_metrics = metric(train.iloc[fit], predict(model, train.iloc[fit], features[variant]))
            saved = pd.read_parquet(folder / 'validation_predictions.parquet')
            if saved.row_index.tolist() != val.tolist():
                raise ValueError('Fold rows changed')
            val_metrics = metric(train.iloc[val], saved.ct_probability.to_numpy())
            folds.append({'fold': number, 'train': train_metrics, 'validation': val_metrics,
                          'gap_pp': 100 * (train_metrics['accuracy'] - val_metrics['accuracy'])})
        row = {'label': LABELS[variant], 'feature_count': len(features[variant]),
               **{key: metric(frames[key], probabilities[key]) for key in frames},
               'folds': folds, 'cohorts': {key: slices(frames[key], probabilities[key]) for key in frames}}
        row['gap_train_oof_pp'] = 100 * (row['final_train']['accuracy'] - row['oof']['accuracy'])
        row['fold_gap_mean_pp'] = float(np.mean([fold['gap_pp'] for fold in folds]))
        model_reports[variant] = row
        print({variant: {key: round(100 * row[key]['accuracy'], 3) for key in frames},
               'gap_train_oof_pp': row['gap_train_oof_pp']}, flush=True)
    complexity = []
    for leaves in [7, 15, 31]:
        candidate = f'hgb_lr_0_1_leaf_{leaves}_l2_0'
        validation = old_selection['validation_candidates'][candidate]
        training_scores = []
        if leaves == 7:
            training_scores = [f['train']['accuracy'] for f in model_reports['baseline']['folds']]
        else:
            for number, (fit, _) in enumerate(context.splits(), 1):
                model = joblib.load(OLD / 'candidates' / candidate / f'fold_{number}' / 'model.joblib')
                p = predict(model, train.iloc[fit], features['baseline'])
                training_scores.append(metric(train.iloc[fit], p)['accuracy'])
        complexity.append({'candidate_id': candidate, 'max_leaf_nodes': leaves,
                           'parameters': validation['parameters'],
                           'fold_train_accuracy': training_scores,
                           'fold_train_accuracy_mean': float(np.mean(training_scores)),
                           'oof_accuracy': validation['accuracy'], 'oof_brier': validation['brier'],
                           'note': 'Saved previous candidates, no new fitting or parameter selection'})
    report = {'schema_version': 1, 'diagnostic_only': True, 'no_training_performed': True,
              'created_utc': datetime.now(timezone.utc).isoformat(), 'variant_order': ORDER,
              'models': model_reports, 'complexity': complexity, 'counts': context.counts,
              'notes': ['Final training is resubstitution, not independent accuracy.',
                        'OOF uses held-out whole training demos but was reused for earlier selection.',
                        'Both monitoring cohorts have been repeatedly viewed; no fresh holdout.',
                        'Train-vs-OOF gap supports overfitting but does not identify a unique cause or irreducible ceiling.',
                        'Confidence thresholds .8/.9 and phases are fixed descriptive slices, not a selected deployment policy.'],
              'source_hashes': sources,
              'references': ['https://scikit-learn.org/stable/modules/learning_curve.html',
                             'https://scikit-learn.org/stable/modules/calibration.html']}
    for relative, expected in sources.items():
        if digest(ROOT / relative) != expected:
            raise ValueError('A prior artifact changed during diagnosis: ' + relative)
    pd.concat(train_predictions, ignore_index=True).to_parquet(OUT / 'training_predictions.parquet', index=False)
    plot(report)
    write_json(OUT / 'train_validation.json', report)
    print({'complexity': complexity, 'preserved_files': len(sources)}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
