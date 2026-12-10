"""Controlled feature ablation: reuse HGB136, fit interactions, then past motion.

No new parameter search. The same five whole-demo folds, mean-one inverse
round weights, threshold and selected HGB parameters are frozen before fitting.
Run evaluate_interaction_hgb.py only after all variants have been frozen.
"""

import shutil
import subprocess
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from tuning_common import (ROOT, METADATA, digest, evaluate, load_context,
                           prediction_rows, read_json, round_weights,
                           select_candidate, write_json)
from train_position_model import split_stage_states, snapshot_keys_sha256

DATA = ROOT / 'data/position_dataset_70/interactions'
OUT = DATA / 'hgb_ablation'
OLD = ROOT / 'data/position_dataset_70/tactical/hgb'
ARCHIVE = ROOT / 'data/history/before_player_interactions'
ORDER = ['baseline', 'interactions', 'motion']
LABELS = {'baseline': 'HGB · исходные 136 признаков',
          'interactions': 'HGB · + взаимодействия игроков',
          'motion': 'HGB · + взаимодействия и движение'}
ALGORITHM = 'HistGradientBoosting'


def preserve_previous():
    """Archive the old history and fingerprint prior artifacts without copying models."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'baseline_preservation.json'
    if path.exists():
        assert_preserved()
        return
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    history = read_json(ROOT / 'experiment_history.json')
    for name in ['experiment_history.json', 'experiment_history.png']:
        source, target = ROOT / name, ARCHIVE / name
        if target.exists() and digest(target) != digest(source):
            raise ValueError('Prior history archive differs; refuse to overwrite')
        if not target.exists():
            shutil.copy2(source, target)
    extensions = {'.json', '.png', '.joblib', '.keras', '.npz', '.parquet', '.csv', '.xlsx', '.pkl'}
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf8').split('\0')
    preserved = {}
    for relative in tracked:
        if not relative or relative in {'experiment_history.json', 'experiment_history.png'}:
            continue
        item = ROOT / relative
        if item.suffix.lower() in extensions and not item.is_relative_to(DATA):
            preserved[relative] = digest(item)
    for name in ['experiment_history.json', 'experiment_history.png']:
        item = ARCHIVE / name
        preserved[item.relative_to(ROOT).as_posix()] = digest(item)
    write_json(path, {'artifacts': preserved, 'prior_history_runs': len(history['runs']),
                     'created_utc': datetime.now(timezone.utc).isoformat()})


def assert_preserved():
    for relative, expected in read_json(OUT / 'baseline_preservation.json')['artifacts'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f'Earlier artifact changed: {relative}')


def load_data():
    context = load_context()
    original = pd.read_parquet(context.states_path)
    states = pd.read_parquet(DATA / 'position_states.parquet')
    pd.testing.assert_frame_equal(states[original.columns], original, check_exact=True)
    train, test, reserved = split_stage_states(states)
    pd.testing.assert_frame_equal(train[context.train.columns], context.train, check_exact=True)
    manifest = read_json(DATA / 'feature_manifest.json')
    if manifest['states_sha256'] != digest(DATA / 'position_states.parquet'):
        raise ValueError('Enhanced data differs from its manifest')
    for name, expected in manifest['input_hashes'].items():
        if digest(ROOT / manifest['input_paths'][name]) != expected:
            raise ValueError(f'Feature build input changed: {name}')
    sets = manifest['feature_sets']
    features = {'baseline': sets['baseline'], 'interactions': sets['interactions'],
                'motion': sets['movement']}
    if features['baseline'] != context.features:
        raise ValueError('Baseline features changed')
    for previous, current in zip(ORDER, ORDER[1:]):
        if (features[current][:len(features[previous])] != features[previous]
                or len(features[current]) <= len(features[previous])):
            raise ValueError('Feature ablation must be strictly additive')
    if (len(set(features['motion'])) != len(features['motion'])
            or set(METADATA) & set(features['motion'])
            or not np.isfinite(states[features['motion']].to_numpy(dtype=float)).all()):
        raise ValueError('Duplicate, metadata or non-finite predictors')
    return context, states, train, features, reserved


def freeze_plan(context, train, features):
    old_selection = read_json(OLD / 'selection.json')
    old_complete = read_json(OLD / 'training_complete.json')
    for filename, expected in old_complete['artifacts'].items():
        if digest(OLD / filename) != expected:
            raise ValueError(f'Old HGB artifact changed: {filename}')
    parameters = old_selection['selected_parameters']
    old_parameters = joblib.load(OLD / 'position_model.joblib')['model'].get_params()
    if any(old_parameters[name] != value for name, value in parameters.items()):
        raise ValueError('Old final HGB parameters differ from selection')
    paths = [DATA / 'position_states.parquet', DATA / 'feature_manifest.json',
             ROOT / 'interaction_features.py', ROOT / 'build_interaction_dataset.py',
             ROOT / 'train_interaction_hgb.py', ROOT / 'tuning_common.py',
             ROOT / 'train_position_model.py', OLD / 'position_model.joblib',
             OLD / 'selection.json', OLD / 'training_complete.json',
             OLD / 'validation_predictions.parquet', OLD / 'test_predictions.parquet',
             OLD / 'reused5_predictions.parquet']
    folds = []
    for number, (fit, val) in enumerate(context.splits(), 1):
        prior = OLD / 'candidates' / old_selection['selected_candidate'] / f'fold_{number}'
        saved = pd.read_parquet(prior / 'validation_predictions.parquet')
        expected = train.iloc[val]
        if saved.row_index.tolist() != val.tolist():
            raise ValueError('Fold row indices differ from the original experiment')
        pd.testing.assert_frame_equal(saved[METADATA].reset_index(drop=True),
                                      expected[METADATA].reset_index(drop=True), check_exact=True)
        history = read_json(prior / 'history.json')
        fit_names, val_names = sorted(train.iloc[fit].demo_filename.unique()), sorted(expected.demo_filename.unique())
        if history['train_demos'] != fit_names or history['validation_demos'] != val_names:
            raise ValueError('Fold demo membership changed')
        for filename, expected_hash in history['artifacts'].items():
            if digest(prior / filename) != expected_hash:
                raise ValueError('Original fold checkpoint changed')
            paths.append(prior / filename)
        paths.append(prior / 'history.json')
        folds.append({'fold': number, 'train_demos': fit_names, 'validation_demos': val_names,
                      'train_rows': len(fit), 'validation_rows': len(val),
                      'validation_keys_sha256': snapshot_keys_sha256(expected)})
    plan = {'schema_version': 1, 'experiment': 'hgb_player_ablation',
            'source_tuning_plan_sha256': context.plan_sha256, 'parameters': parameters,
            'variant_order': ORDER, 'features': features, 'folds': folds,
            'inputs': {path.relative_to(ROOT).as_posix(): digest(path) for path in paths},
            'counts': context.counts, 'threshold': .5,
            'weights': 'mean-one inverse snapshots per round within each fitting partition',
            'scaler': False, 'early_stopping': False, 'threads': 4,
            'selection_policy': 'pooled training OOF accuracy@0.5; then round-weighted Brier; then order',
            'parameter_search': False, 'baseline_predictions_reused': True,
            'monitoring_used_for_selection': False, 'fresh_holdout': False,
            'limits': 'Parameters and folds were used in earlier experiments; OOF selection is exploratory, not nested independent testing.'}
    path = OUT / 'plan.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('Existing frozen ablation plan differs')
    write_json(path, plan)
    return plan


def assert_inputs(plan):
    for relative, expected in plan['inputs'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f'Frozen experiment input changed: {relative}')


def main():
    if (OUT / 'training_complete.json').exists():
        raise ValueError('Completed ablation exists; preserve it')
    preserve_previous()
    context, states, train, features, reserved = load_data()
    plan = freeze_plan(context, train, features)
    plan_sha = digest(OUT / 'plan.json')
    baseline = pd.read_parquet(OLD / 'validation_predictions.parquet')
    pd.testing.assert_frame_equal(baseline[METADATA], train[METADATA], check_exact=True)
    if baseline.row_index.tolist() != list(range(len(train))):
        raise ValueError('Baseline OOF order differs')
    results = {'baseline': {'algorithm': ALGORITHM, **evaluate(train.ct_win,
                baseline.ct_probability.to_numpy(), round_weights(train))}}
    old_validation = read_json(OLD / 'selection.json')['validation']
    for metric in ['accuracy', 'brier', 'round_weighted_brier']:
        if not np.isclose(results['baseline'][metric], old_validation[metric], rtol=0, atol=1e-14):
            raise ValueError('Reused baseline metrics differ')
    started = time.monotonic()
    artifacts = {}
    for variant in ORDER[1:]:
        out = OUT / variant
        out.mkdir(parents=True, exist_ok=True)
        probability, fold_results = np.full(len(train), np.nan), []
        for number, (fit, val) in enumerate(context.splits(), 1):
            context.assert_frozen()
            assert_inputs(plan)
            folder = out / f'fold_{number}'
            folder.mkdir(exist_ok=True)
            if any(folder.iterdir()):
                raise ValueError('Partial fold already exists; do not silently overwrite')
            fitting, validating = train.iloc[fit], train.iloc[val]
            start = time.monotonic()
            model = HistGradientBoostingClassifier(**plan['parameters'])
            model.fit(fitting[features[variant]], fitting.ct_win, sample_weight=round_weights(fitting))
            if model.do_early_stopping_ or model.n_iter_ != plan['parameters']['max_iter']:
                raise ValueError('Unexpected internal validation or iteration count')
            probability[val] = model.predict_proba(validating[features[variant]])[:, list(model.classes_).index(1)]
            joblib.dump(model, folder / 'model.joblib', compress=3)
            prediction_rows(validating, probability[val], val).to_parquet(folder / 'validation_predictions.parquet', index=False)
            record = {**plan['folds'][number - 1], 'parameters': plan['parameters'],
                      'feature_count': len(features[variant]), 'elapsed_seconds': time.monotonic() - start,
                      'iterations': int(model.n_iter_), 'early_stopping_used': bool(model.do_early_stopping_),
                      **evaluate(validating.ct_win, probability[val], round_weights(validating)),
                      'artifacts': {name: digest(folder / name) for name in ['model.joblib', 'validation_predictions.parquet']}}
            write_json(folder / 'history.json', record)
            fold_results.append(record)
            print(f'{variant} fold {number}/5: accuracy={record["accuracy"]:.4%}', flush=True)
        if not np.isfinite(probability).all():
            raise ValueError('Incomplete OOF')
        score = {'algorithm': ALGORITHM, **evaluate(train.ct_win, probability, round_weights(train)),
                 'folds': fold_results}
        results[variant] = score
        prediction_rows(train, probability).to_parquet(out / 'validation_predictions.parquet', index=False)
        write_json(out / 'validation_metrics.json', score)
        model = HistGradientBoostingClassifier(**plan['parameters'])
        model.fit(train[features[variant]], train.ct_win, sample_weight=round_weights(train))
        joblib.dump({'model': model, 'features': features[variant], 'name': 'С позициями',
                     'algorithm': ALGORITHM, 'experiment': 'hgb_player_ablation',
                     'feature_set': variant, 'plan_sha256': plan_sha,
                     'selected_parameters': plan['parameters']}, out / 'position_model.joblib', compress=3)
        for item in out.rglob('*'):
            if item.is_file():
                artifacts[item.relative_to(ROOT).as_posix()] = digest(item)
        print(f'{variant}: pooled OOF accuracy={score["accuracy"]:.4%}, Brier={score["brier"]:.6f}', flush=True)
    selected = select_candidate(results, ORDER)
    selection = {'selected_variant': selected, 'oof_models': results, 'parameters': plan['parameters'],
                 'plan_sha256': plan_sha, 'monitoring_used_for_selection': False,
                 'selection_policy': plan['selection_policy']}
    write_json(OUT / 'selection.json', selection)
    artifacts[(OUT / 'selection.json').relative_to(ROOT).as_posix()] = digest(OUT / 'selection.json')
    context.assert_frozen()
    assert_inputs(plan)
    assert_preserved()
    write_json(OUT / 'training_complete.json', {'schema_version': 1, 'experiment': 'hgb_player_ablation',
        'plan_sha256': plan_sha, 'selected_variant': selected, 'artifacts': artifacts,
        'counts': context.counts, 'monitoring_inference_performed': False,
        'runtime': {'sklearn': sklearn.__version__, 'numpy': np.__version__},
        'training': {'new_cv_fits': 10, 'new_final_fits': 2, 'baseline_fits_reused': 6,
                     'elapsed_seconds': time.monotonic() - started}})
    print({'selected_on_oof': selected, 'oof_accuracy': {v: s['accuracy'] for v, s in results.items()}}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
