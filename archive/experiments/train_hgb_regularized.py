"""Train-only bounded regularization search, preserving every previous model.

18 structural configurations x four globally chosen boosting lengths. Each
fold fits once to200 trees; public staged_predict_proba evaluates exact prefixes.
No random internal validation, early stopping or monitoring-set selection.
"""

import itertools
import shutil
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from tuning_common import (ROOT, METADATA, digest, read_json, write_json, load_context,
                           evaluate, round_weights, prediction_rows, select_candidate)

OLD = ROOT / 'data/position_dataset_70/tactical/hgb'
OUT = ROOT / 'data/position_dataset_70/tactical/hgb_regularized'
ARCHIVE = ROOT / 'data/history/before_hgb_regularization'
DIAG = ROOT / 'reports/2026-12-06/hgb_diagnostics'
ITERATIONS = [25, 50, 100, 200]
ALGORITHM = 'HistGradientBoosting'


def preserve():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'baseline_preservation.json'
    if path.exists():
        assert_preserved()
        return
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for name in ['experiment_history.json', 'experiment_history.png']:
        source, target = ROOT / name, ARCHIVE / name
        if target.exists() and digest(target) != digest(source):
            raise ValueError('Pre-regularization history archive differs')
        if not target.exists():
            shutil.copy2(source, target)
    previous = read_json(DIAG / 'preservation.json')
    artifacts = {}
    for relative in previous:
        if relative not in {'experiment_history.json', 'experiment_history.png'}:
            artifacts[relative] = digest(ROOT / relative)
    for folder in [DIAG, ROOT / 'data/position_dataset_70/interactions', ARCHIVE]:
        for item in folder.rglob('*'):
            if item.is_file():
                artifacts[item.relative_to(ROOT).as_posix()] = digest(item)
    write_json(path, {'artifacts': artifacts, 'prior_history_runs': len(read_json(ROOT / 'experiment_history.json')['runs'])})


def assert_preserved():
    for relative, expected in read_json(OUT / 'baseline_preservation.json')['artifacts'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Previous artifact changed: ' + relative)


def make_configs():
    specs = [(0.1, leaf, minimum, l2) for leaf, minimum, l2 in itertools.product([3, 5, 7], [100, 300], [10., 50.])]
    specs += [(0.05, leaf, 200, l2) for leaf, l2 in itertools.product([3, 5, 7], [10., 50.])]
    return [{'id': f"reg_lr_{str(lr).replace('.', '_')}_leaf_{leaf}_min_{minimum}_l2_{int(l2)}",
             'parameters': {'learning_rate': lr, 'max_leaf_nodes': leaf, 'min_samples_leaf': minimum,
                            'l2_regularization': l2, 'max_iter': 200, 'max_features': 1.0,
                            'max_bins': 255, 'random_state': 42, 'early_stopping': False}}
            for lr, leaf, minimum, l2 in specs]


def assert_inputs(plan):
    for relative, expected in plan['inputs'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Frozen input changed: ' + relative)


def freeze_plan(context):
    selection = read_json(OLD / 'selection.json')
    paths = [context.states_path, context.plan_path, context.events_path, context.manifest_path,
             context.zones_path, OLD / 'selection.json', OLD / 'position_model.joblib',
             OLD / 'validation_predictions.parquet', OLD / 'test_predictions.parquet',
             OLD / 'reused5_predictions.parquet', DIAG / 'train_validation.json',
             ROOT / 'train_hgb_regularized.py', ROOT / 'tuning_common.py', ROOT / 'train_position_model.py']
    folds = []
    for number, (fit, val) in enumerate(context.splits(), 1):
        folder = OLD / 'candidates' / selection['selected_candidate'] / f'fold_{number}'
        saved = pd.read_parquet(folder / 'validation_predictions.parquet')
        record = read_json(folder / 'history.json')
        if saved.row_index.tolist() != val.tolist():
            raise ValueError('Original folds differ')
        pd.testing.assert_frame_equal(saved[METADATA].reset_index(drop=True), context.train.iloc[val][METADATA].reset_index(drop=True), check_exact=True)
        fit_names = sorted(context.train.iloc[fit].demo_filename.unique())
        val_names = sorted(context.train.iloc[val].demo_filename.unique())
        if record['train_demos'] != fit_names or record['validation_demos'] != val_names or set(fit_names) & set(val_names):
            raise ValueError('Original demo memberships differ')
        paths += [folder / 'history.json', folder / 'validation_predictions.parquet']
        folds.append({'fold': number, 'train_demos': fit_names, 'validation_demos': val_names,
                      'fit_row_indices': fit.tolist(), 'validation_row_indices': val.tolist()})
    configs = make_configs()
    order = ['baseline'] + [config['id'] + f'_iter_{step}' for config in configs for step in ITERATIONS]
    plan = {'schema_version': 1, 'experiment': 'hgb_regularization', 'configs': configs,
            'iterations': ITERATIONS, 'candidate_order': order, 'features': context.features,
            'folds': folds, 'counts': context.counts, 'baseline_directory': OLD.relative_to(ROOT).as_posix(),
            'baseline_parameters': selection['selected_parameters'], 'threshold': .5,
            'inputs': {p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
            'weights': 'mean-one inverse snapshots per round within each fitting partition',
            'selection_policy': 'pooled training OOF accuracy@0.5; then round_weighted_brier; then fixed order',
            'gap_used_for_selection': False, 'monitoring_used_for_selection': False, 'fresh_holdout': False,
            'native_early_stopping': False, 'scaler_used': False, 'threads': 4,
            'stage_policy': 'One boosting length chosen globally across five training folds; no per-fold best stage.',
            'budget': {'configs': 18, 'new_candidates': 72, 'cv_fits': 90, 'final_fits': 1},
            'notes': ['All original snapshots retained; no event/time gate.',
                      'Previous OOF and monitoring sets were viewed; this is exploratory selection, not a fresh test.',
                      'A smaller train-validation gap alone does not qualify as improved generalization.']}
    path = OUT / 'plan.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('Frozen search plan differs')
    write_json(path, plan)
    return plan


def stage_predictions(model, frame, features):
    column = list(model.classes_).index(1)
    return {number: p[:, column].copy() for number, p in enumerate(model.staged_predict_proba(frame[features]), 1)
            if number in ITERATIONS}


def main():
    if (OUT / 'training_complete.json').exists():
        raise ValueError('Completed experiment exists; preserve it')
    preserve()
    context = load_context()
    plan = freeze_plan(context)
    plan_sha = digest(OUT / 'plan.json')
    train, features = context.train, context.features
    old_oof = pd.read_parquet(OLD / 'validation_predictions.parquet')
    pd.testing.assert_frame_equal(old_oof[METADATA], train[METADATA], check_exact=True)
    oof_all = prediction_rows(train, old_oof.ct_probability.to_numpy()).rename(columns={'ct_probability': 'baseline'})
    old_validation = read_json(OLD / 'selection.json')['validation']
    old_diag = read_json(DIAG / 'train_validation.json')['models']['baseline']
    results = {'baseline': {**evaluate(train.ct_win, old_oof.ct_probability, round_weights(train)),
                           'parameters': plan['baseline_parameters'],
                           'fold_train_accuracy_mean': float(np.mean([f['train']['accuracy'] for f in old_diag['folds']])),
                           'fold_train_brier_mean': float(np.mean([f['train']['brier'] for f in old_diag['folds']])),
                           'fold_gap_mean_pp': old_diag['fold_gap_mean_pp']}}
    if abs(results['baseline']['accuracy'] - old_validation['accuracy']) > 1e-14:
        raise ValueError('Reused baseline differs')
    start = time.monotonic()
    for config_number, config in enumerate(plan['configs'], 1):
        predictions = {step: np.full(len(train), np.nan) for step in ITERATIONS}
        fold_records = []
        for number, (fit, val) in enumerate(context.splits(), 1):
            context.assert_frozen()
            assert_inputs(plan)
            if digest(OUT / 'plan.json') != plan_sha:
                raise ValueError('Plan changed while training')
            folder = OUT / 'configs' / config['id'] / f'fold_{number}'
            folder.mkdir(parents=True, exist_ok=True)
            history_path = folder / 'history.json'
            if history_path.exists():
                record = read_json(history_path)
                for filename, expected in record['artifacts'].items():
                    if digest(folder / filename) != expected:
                        raise ValueError('Resume checkpoint differs')
                if record['plan_sha256'] != plan_sha or record['parameters'] != config['parameters']:
                    raise ValueError('Resume protocol differs')
                saved = pd.read_parquet(folder / 'validation_predictions.parquet')
                if saved.row_index.tolist() != val.tolist():
                    raise ValueError('Resume indices differ')
                for step in ITERATIONS:
                    predictions[step][val] = saved[f'p_iter_{step}'].to_numpy()
            else:
                if any(folder.iterdir()):
                    raise ValueError('Incomplete fold exists; do not overwrite silently')
                fitting, validating = train.iloc[fit], train.iloc[val]
                tick = time.monotonic()
                model = HistGradientBoostingClassifier(**config['parameters'])
                model.fit(fitting[features], fitting.ct_win, sample_weight=round_weights(fitting))
                if model.do_early_stopping_ or model.n_iter_ != 200:
                    raise ValueError('Unexpected internal validation/stopping')
                p_fit = stage_predictions(model, fitting, features)
                p_val = stage_predictions(model, validating, features)
                saved = prediction_rows(validating, p_val[200], val).drop(columns='ct_probability')
                stages = {}
                for step in ITERATIONS:
                    predictions[step][val] = p_val[step]
                    saved[f'p_iter_{step}'] = p_val[step]
                    stages[str(step)] = {'train': evaluate(fitting.ct_win, p_fit[step], round_weights(fitting)),
                                         'validation': evaluate(validating.ct_win, p_val[step], round_weights(validating))}
                joblib.dump(model, folder / 'model.joblib', compress=3)
                saved.to_parquet(folder / 'validation_predictions.parquet', index=False)
                record = {'fold': number, 'plan_sha256': plan_sha, 'parameters': config['parameters'],
                          'train_demos': plan['folds'][number - 1]['train_demos'],
                          'validation_demos': plan['folds'][number - 1]['validation_demos'],
                          'stages': stages, 'elapsed_seconds': time.monotonic() - tick,
                          'native_early_stopping_used': False,
                          'artifacts': {name: digest(folder / name) for name in ['model.joblib', 'validation_predictions.parquet']}}
                write_json(history_path, record)
            fold_records.append(record)
        for step in ITERATIONS:
            p = predictions[step]
            if not np.isfinite(p).all():
                raise ValueError('Incomplete stage OOF')
            candidate = config['id'] + f'_iter_{step}'
            oof_all[candidate] = p
            fit_accuracy = [r['stages'][str(step)]['train']['accuracy'] for r in fold_records]
            fit_brier = [r['stages'][str(step)]['train']['brier'] for r in fold_records]
            gaps = [100 * (r['stages'][str(step)]['train']['accuracy'] - r['stages'][str(step)]['validation']['accuracy']) for r in fold_records]
            results[candidate] = {'parameters': {**config['parameters'], 'max_iter': step},
                **evaluate(train.ct_win, p, round_weights(train)), 'config_id': config['id'], 'iterations': step,
                'fold_train_accuracy_mean': float(np.mean(fit_accuracy)),
                'fold_train_brier_mean': float(np.mean(fit_brier)), 'fold_gap_mean_pp': float(np.mean(gaps))}
        best = max(results[config['id'] + f'_iter_{step}']['accuracy'] for step in ITERATIONS)
        print(f"Config {config_number}/18 {config['id']}: best stage OOF={best:.4%}", flush=True)
    selected = select_candidate(results, plan['candidate_order'])
    new_order = plan['candidate_order'][1:]
    best_new = select_candidate({key: results[key] for key in new_order}, new_order)
    selected_variant = 'baseline' if selected == 'baseline' else 'regularized'
    selection = {'schema_version': 1, 'experiment': 'hgb_regularization', 'plan_sha256': plan_sha,
                 'selected_candidate': selected, 'best_new_candidate': best_new, 'selected_variant': selected_variant,
                 'selected_parameters': results[best_new]['parameters'], 'validation_candidates': results,
                 'monitoring_used_for_selection': False, 'test_used_for_selection': False,
                 'gap_used_for_selection': False, 'selection_policy': plan['selection_policy']}
    write_json(OUT / 'selection.json', selection)
    oof_all.to_parquet(OUT / 'oof_all.parquet', index=False)
    prediction_rows(train, oof_all[best_new].to_numpy()).to_parquet(OUT / 'validation_predictions.parquet', index=False)
    model = HistGradientBoostingClassifier(**results[best_new]['parameters'])
    model.fit(train[features], train.ct_win, sample_weight=round_weights(train))
    p_train = model.predict_proba(train[features])[:, list(model.classes_).index(1)]
    prediction_rows(train, p_train).to_parquet(OUT / 'train_predictions.parquet', index=False)
    train_metrics = evaluate(train.ct_win, p_train, round_weights(train))
    write_json(OUT / 'train_metrics.json', train_metrics)
    joblib.dump({'model': model, 'features': features, 'name': 'С позициями', 'algorithm': ALGORITHM,
                 'feature_source': 'snapshot', 'feature_set': 'tactical', 'experiment': 'hgb_regularization',
                 'tuning': True, 'selected_candidate': best_new, 'selected_parameters': results[best_new]['parameters'],
                 'selected_for_use': selected_variant == 'regularized', 'plan_sha256': plan_sha, **context.hashes},
                OUT / 'position_model.joblib', compress=3)
    context.assert_frozen()
    assert_inputs(plan)
    assert_preserved()
    artifacts = {p.relative_to(ROOT).as_posix(): digest(p) for p in OUT.rglob('*') if p.is_file()
                 and p.name not in {'training_complete.json', 'baseline_preservation.json'}}
    write_json(OUT / 'training_complete.json', {'schema_version': 1, 'experiment': 'hgb_regularization',
        'plan_sha256': plan_sha, 'selected_candidate': selected, 'best_new_candidate': best_new,
        'selected_variant': selected_variant, 'counts': context.counts, 'artifacts': artifacts,
        'monitoring_inference_performed': False, 'runtime': {'sklearn': sklearn.__version__, 'numpy': np.__version__},
        'training': {'configs': 18, 'new_candidates': 72, 'cv_fits': 90, 'final_fits': 1,
                     'elapsed_seconds': time.monotonic() - start}})
    print({'selected': selected, 'best_new': best_new, 'old_oof': results['baseline']['accuracy'],
           'new_oof': results[best_new]['accuracy'], 'new_train': train_metrics['accuracy']}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
