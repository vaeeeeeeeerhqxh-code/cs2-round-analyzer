"""Fixed-parameter, whole-demo learning curve and separate height ablation.

45 smaller-subset fits + five height CV fits + one final height fit. The five
existing original HGB folds supply a single full-size endpoint. Controls are
read only later by evaluate_hgb_learning_height.py, after selection is frozen.
"""

import math
import shutil
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from tuning_common import (ROOT, METADATA, digest, evaluate, load_context,
    prediction_rows, read_json, round_weights, select_candidate, write_json)

DATA = ROOT / 'data/position_dataset_70/height'
OUT = DATA / 'hgb_experiment'
OLD = ROOT / 'data/position_dataset_70/tactical/hgb'
REG = ROOT / 'data/position_dataset_70/tactical/hgb_regularized'
ARCHIVE = ROOT / 'data/history/before_learning_height'
FRACTIONS = [.25, .5, .75, 1.]
SEEDS = [42, 137, 2026]
ORDER = ['baseline', 'height']
LABELS = {'baseline': 'HGB · исходные 136 признаков', 'height': 'HGB · + высота игроков'}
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
            raise ValueError('Existing history archive differs')
        if not target.exists():
            shutil.copy2(source, target)
    artifacts = read_json(REG / 'baseline_preservation.json')['artifacts'].copy()
    for folder in [REG, ARCHIVE]:
        for item in folder.rglob('*'):
            if item.is_file():
                artifacts[item.relative_to(ROOT).as_posix()] = digest(item)
    for relative, expected in artifacts.items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Prior artifact already changed: ' + relative)
    write_json(path, {'artifacts': artifacts,
                     'prior_history_runs': len(read_json(ROOT / 'experiment_history.json')['runs'])})


def assert_preserved():
    for relative, expected in read_json(OUT / 'baseline_preservation.json')['artifacts'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Prior artifact changed: ' + relative)


def load_data():
    from height_features import HEIGHT_FEATURES, HEIGHT_MODEL_FEATURES
    context = load_context()
    original = pd.read_parquet(context.states_path)
    states = pd.read_parquet(DATA / 'position_states.parquet')
    pd.testing.assert_frame_equal(states[original.columns], original, check_exact=True)
    manifest = read_json(DATA / 'feature_manifest.json')
    if digest(DATA / 'position_states.parquet') != manifest['states_sha256']:
        raise ValueError('Height data differs from manifest')
    for key, expected in manifest['input_hashes'].items():
        if digest(ROOT / manifest['input_paths'][key]) != expected:
            raise ValueError('Feature source changed: ' + key)
    features = {'baseline': context.features, 'height': list(HEIGHT_MODEL_FEATURES)}
    if (len(HEIGHT_FEATURES) != 23 or len(features['height']) != 159
            or features['height'] != context.features + list(HEIGHT_FEATURES)
            or len(set(features['height'])) != 159
            or set(METADATA) & set(features['height'])
            or not np.isfinite(states[features['height']].to_numpy(float)).all()):
        raise ValueError('Expected exactly 136 original plus 23 finite height features')
    train = states[states.split.eq('train')].reset_index(drop=True)
    pd.testing.assert_frame_equal(train[context.train.columns], context.train, check_exact=True)
    return context, states, train, features


def assert_inputs(plan, expected_plan_sha=None):
    if (expected_plan_sha is not None and digest(OUT / 'plan.json') != expected_plan_sha
            or read_json(OUT / 'plan.json') != plan):
        raise ValueError('Frozen plan changed')
    for relative, expected in plan['inputs'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Frozen input changed: ' + relative)


def freeze_plan(context, train, features):
    selection = read_json(OLD / 'selection.json')
    parameters = selection['selected_parameters']
    model = joblib.load(OLD / 'position_model.joblib')['model']
    if any(model.get_params()[key] != value for key, value in parameters.items()):
        raise ValueError('Original HGB parameters differ')
    paths = [context.states_path, context.plan_path, context.events_path,
        context.manifest_path, context.zones_path, DATA / 'position_states.parquet',
        DATA / 'feature_manifest.json', ROOT / 'height_features.py',
        ROOT / 'build_height_dataset.py', ROOT / 'train_hgb_learning_height.py',
        ROOT / 'tuning_common.py', ROOT / 'train_position_model.py',
        OLD / 'selection.json', OLD / 'position_model.joblib',
        OLD / 'validation_predictions.parquet', OLD / 'test_predictions.parquet',
        OLD / 'reused5_predictions.parquet']
    folds = []
    for number, (fit, val) in enumerate(context.splits(), 1):
        original = OLD / 'candidates' / selection['selected_candidate'] / f'fold_{number}'
        record = read_json(original / 'history.json')
        saved = pd.read_parquet(original / 'validation_predictions.parquet')
        names = sorted(train.iloc[fit].demo_filename.unique())
        validation_names = sorted(train.iloc[val].demo_filename.unique())
        if (saved.row_index.tolist() != val.tolist() or record['train_demos'] != names
                or record['validation_demos'] != validation_names or set(names) & set(validation_names)):
            raise ValueError('Original split changed')
        pd.testing.assert_frame_equal(saved[METADATA].reset_index(drop=True),
            train.iloc[val][METADATA].reset_index(drop=True), check_exact=True)
        for filename, expected in record['artifacts'].items():
            if digest(original / filename) != expected:
                raise ValueError('Original checkpoint changed')
            paths.append(original / filename)
        paths.append(original / 'history.json')
        subsets = []
        for seed in SEEDS:
            ordered = np.random.default_rng(seed + 1009 * number).permutation(names).tolist()
            for fraction in FRACTIONS[:-1]:
                chosen = ordered[:math.ceil(len(names) * fraction)]
                indices = fit[train.iloc[fit].demo_filename.isin(chosen).to_numpy()]
                subsets.append({'seed': seed, 'fraction': fraction,
                    'ordered_train_demos': ordered, 'train_demos': sorted(chosen),
                    'fit_row_indices': indices.tolist()})
        folds.append({'fold': number, 'train_demos': names, 'validation_demos': validation_names,
            'fit_row_indices': fit.tolist(), 'validation_row_indices': val.tolist(),
            'source_model_file': (original / 'model.joblib').relative_to(ROOT).as_posix(),
            'curve_subsets': subsets})
    plan = {'schema_version': 1, 'experiment': 'hgb_learning_height',
        'parameters': parameters, 'features': features, 'variant_order': ORDER,
        'fractions': FRACTIONS, 'subset_seeds': SEEDS, 'folds': folds,
        'subset_policy': 'ceil(fold train demo count * fraction); nested prefixes of sorted demo names permuted with default_rng(seed+1009*fold); never select by labels',
        'inputs': {path.relative_to(ROOT).as_posix(): digest(path) for path in paths},
        'counts': context.counts, 'threshold': .5, 'threads': 4,
        'weights': 'mean-one inverse states-per-round within each fitting partition',
        'parameter_search': False, 'native_early_stopping': False, 'scaler_used': False,
        'selection_policy': 'height vs baseline pooled OOF accuracy@0.5; then round_weighted_brier; then fixed order',
        'monitoring_used_for_selection': False, 'fresh_holdout': False,
        'all_original_states_kept': True, 'full_endpoint_reused': True,
        'budget': {'curve_fits': 45, 'height_cv_fits': 5, 'height_final_fits': 1,
                   'baseline_fold_models_reused': 5},
        'limitations': ['Original parameters and OOF have been inspected; exploratory, not nested independent testing.',
            'Learning curve ranges reflect three subset orders, not confidence intervals.',
            'Same validation demos at every fraction; no monitoring-set learning curve.',
            'Height is spectator-state geometry, not visibility or proof that a duel is possible.']}
    path = OUT / 'plan.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('Existing frozen plan differs')
    write_json(path, plan)
    return plan


def checkpoint(folder, train, fit, val, features, plan, plan_sha, fold, *, seed=None,
               fraction=None, reuse_path=None):
    """Save enough information to independently replay every fitted partition."""
    folder.mkdir(parents=True, exist_ok=True)
    fitting, validating = train.iloc[fit], train.iloc[val]
    common = {'fold': fold, 'seed': seed, 'fraction': fraction, 'plan_sha256': plan_sha,
        'parameters': plan['parameters'], 'features': features,
        'train_demos': sorted(fitting.demo_filename.unique()),
        'validation_demos': sorted(validating.demo_filename.unique()),
        'fit_rows': len(fit), 'validation_rows': len(val),
        'train_rounds': len(fitting[['demo_sha256', 'round']].drop_duplicates()),
        'reused': reuse_path is not None}
    history_path = folder / 'history.json'
    if history_path.exists():
        history = read_json(history_path)
        if any(history[key] != value for key, value in common.items()):
            raise ValueError('Resume contract differs')
        for name, expected in history['artifacts'].items():
            if digest(folder / name) != expected:
                raise ValueError('Resume artifact changed')
        if digest(ROOT / history['source_model_file']) != history['source_model_sha256']:
            raise ValueError('Resume model changed')
        p = pd.read_parquet(folder / 'validation_predictions.parquet')
        if p.row_index.tolist() != list(val):
            raise ValueError('Resume rows changed')
        return history, p.ct_probability.to_numpy()
    if any(folder.iterdir()):
        raise ValueError('Partial checkpoint exists; refuse silent overwrite')
    started = time.monotonic()
    if reuse_path is None:
        model = HistGradientBoostingClassifier(**plan['parameters'])
        model.fit(fitting[features], fitting.ct_win, sample_weight=round_weights(fitting))
        model_path = folder / 'model.joblib'
        joblib.dump(model, model_path, compress=3)
    else:
        model_path = reuse_path
        model = joblib.load(model_path)
    if (model.do_early_stopping_ or model.n_iter_ != plan['parameters']['max_iter']
            or list(model.classes_) != [0, 1]
            or list(model.feature_names_in_) != features):
        raise ValueError('Wrong model schema/stopping/classes')
    p_fit = model.predict_proba(fitting[features])[:, 1]
    p_val = model.predict_proba(validating[features])[:, 1]
    prediction_rows(fitting, p_fit, fit).to_parquet(folder / 'train_predictions.parquet', index=False)
    prediction_rows(validating, p_val, val).to_parquet(folder / 'validation_predictions.parquet', index=False)
    names = ['train_predictions.parquet', 'validation_predictions.parquet']
    if reuse_path is None:
        names.append('model.joblib')
    history = {**common, 'source_model_file': model_path.relative_to(ROOT).as_posix(),
        'source_model_sha256': digest(model_path),
        'train': evaluate(fitting.ct_win, p_fit, round_weights(fitting)),
        'validation': evaluate(validating.ct_win, p_val, round_weights(validating)),
        'elapsed_seconds': time.monotonic() - started,
        'artifacts': {name: digest(folder / name) for name in names}}
    write_json(history_path, history)
    return history, p_val


def curve_run(train, histories, p, seed, fraction):
    if not np.isfinite(p).all():
        raise ValueError('Incomplete curve OOF')
    result = {'seed': seed, 'fraction': fraction, 'folds': histories,
        'oof': evaluate(train.ct_win, p, round_weights(train)),
        'paired_gap_mean_pp': float(np.mean([100 * (h['train']['accuracy'] - h['validation']['accuracy']) for h in histories]))}
    for side in ['train', 'validation']:
        for metric in ['accuracy', 'brier']:
            result[f'fold_{side}_{metric}_mean'] = float(np.mean([h[side][metric] for h in histories]))
    return result


def summarize_curve(runs):
    points = []
    for fraction in FRACTIONS:
        chosen = [r for r in runs if r['fraction'] == fraction]
        histories = [h for r in chosen for h in r['folds']]
        sizes = [len(h['train_demos']) for h in histories]
        point = {'fraction': fraction, 'repeats': len(chosen), 'fold_models': len(histories),
            'new_fits': sum(not h['reused'] for h in histories),
            'train_demos_min': min(sizes), 'train_demos_max': max(sizes),
            'train_demos_mean': float(np.mean(sizes)),
            'train_states_min': min(h['fit_rows'] for h in histories),
            'train_states_max': max(h['fit_rows'] for h in histories),
            'paired_gap_mean_pp': float(np.mean([r['paired_gap_mean_pp'] for r in chosen]))}
        for side in ['train', 'validation', 'oof']:
            for metric in ['accuracy', 'brier']:
                values = [r['oof'][metric] if side == 'oof' else r[f'fold_{side}_{metric}_mean'] for r in chosen]
                for name, operation in [('mean', np.mean), ('min', np.min), ('max', np.max)]:
                    point[f'{side}_{metric}_{name}'] = float(operation(values))
        points.append(point)
    return {'features': 136, 'fractions': FRACTIONS, 'subset_seeds': SEEDS,
        'full_endpoint_reused': True, 'range_kind': 'min/max across subset-order means, not confidence interval',
        'aggregation': 'train/validation: mean of five fold scores per seed, then mean/range over subset seeds; OOF separately pooled per seed',
        'points': points, 'runs': runs, 'monitoring_used': False, 'parameter_search': False}


def main():
    if (OUT / 'training_complete.json').exists():
        raise ValueError('Completed experiment exists; preserve it')
    preserve()
    context, states, train, features = load_data()
    plan = freeze_plan(context, train, features)
    plan_sha = digest(OUT / 'plan.json')
    started = time.monotonic()
    runs = []
    for fraction in FRACTIONS:
        for seed in ([None] if fraction == 1 else SEEDS):
            p, histories = np.full(len(train), np.nan), []
            run_dir = OUT / 'curve' / ('full' if seed is None else f'seed_{seed}/fraction_{int(100 * fraction)}')
            for fold in plan['folds']:
                assert_inputs(plan, plan_sha)
                number, val = fold['fold'], np.array(fold['validation_row_indices'])
                subset = fold if seed is None else next(s for s in fold['curve_subsets'] if s['seed'] == seed and s['fraction'] == fraction)
                fit = np.array(subset['fit_row_indices'])
                history, probability = checkpoint(run_dir / f'fold_{number}', train, fit, val,
                    features['baseline'], plan, plan_sha, number, seed=seed, fraction=fraction,
                    reuse_path=ROOT / fold['source_model_file'] if seed is None else None)
                histories.append(history)
                p[val] = probability
            record = curve_run(train, histories, p, seed, fraction)
            prediction_rows(train, p).to_parquet(run_dir / 'oof_predictions.parquet', index=False)
            write_json(run_dir / 'run.json', record)
            runs.append(record)
            print(f'Curve {fraction:.0%}, seed={seed}: OOF={record["oof"]["accuracy"]:.4%}', flush=True)
    curve = summarize_curve(runs)
    write_json(OUT / 'curve/report.json', curve)
    baseline = pd.read_parquet(OLD / 'validation_predictions.parquet')
    pd.testing.assert_frame_equal(baseline[METADATA], train[METADATA], check_exact=True)
    full = pd.read_parquet(OUT / 'curve/full/oof_predictions.parquet')
    np.testing.assert_allclose(full.ct_probability, baseline.ct_probability, rtol=0, atol=1e-14)
    p, histories = np.full(len(train), np.nan), []
    for fold in plan['folds']:
        assert_inputs(plan, plan_sha)
        number = fold['fold']
        fit, val = np.array(fold['fit_row_indices']), np.array(fold['validation_row_indices'])
        history, probability = checkpoint(OUT / 'height' / f'fold_{number}', train, fit, val,
            features['height'], plan, plan_sha, number)
        histories.append(history)
        p[val] = probability
        print(f'Height fold {number}/5: accuracy={history["validation"]["accuracy"]:.4%}', flush=True)
    if not np.isfinite(p).all():
        raise ValueError('Incomplete height OOF')
    prediction_rows(train, p).to_parquet(OUT / 'height/validation_predictions.parquet', index=False)
    oof = {'baseline': {'algorithm': ALGORITHM, **evaluate(train.ct_win, baseline.ct_probability, round_weights(train))},
           'height': {'algorithm': ALGORITHM, **evaluate(train.ct_win, p, round_weights(train))}}
    selected = select_candidate(oof, ORDER)
    write_json(OUT / 'selection.json', {'schema_version': 1, 'plan_sha256': plan_sha,
        'selected_variant': selected, 'oof_models': oof, 'height_folds': histories,
        'parameters': plan['parameters'], 'monitoring_used_for_selection': False,
        'selection_policy': plan['selection_policy']})
    model = HistGradientBoostingClassifier(**plan['parameters'])
    model.fit(train[features['height']], train.ct_win, sample_weight=round_weights(train))
    p_train = model.predict_proba(train[features['height']])[:, 1]
    prediction_rows(train, p_train).to_parquet(OUT / 'height/train_predictions.parquet', index=False)
    write_json(OUT / 'height/train_metrics.json', evaluate(train.ct_win, p_train, round_weights(train)))
    joblib.dump({'model': model, 'features': features['height'], 'algorithm': ALGORITHM,
        'name': 'С позициями', 'experiment': 'hgb_learning_height', 'feature_set': 'height',
        'feature_source': 'snapshot', 'plan_sha256': plan_sha, 'parameters': plan['parameters'],
        'selected_for_use': selected == 'height', 'dataset_sha256': digest(DATA / 'position_states.parquet'),
        'zones_sha256': context.hashes['zones_sha256']}, OUT / 'height/position_model.joblib', compress=3)
    context.assert_frozen()
    assert_inputs(plan, plan_sha)
    assert_preserved()
    artifacts = {p.relative_to(ROOT).as_posix(): digest(p) for p in OUT.rglob('*') if p.is_file()
                 and p.name not in {'baseline_preservation.json', 'training_complete.json'}}
    write_json(OUT / 'training_complete.json', {'schema_version': 1,
        'experiment': 'hgb_learning_height', 'plan_sha256': plan_sha,
        'selected_variant': selected, 'counts': context.counts, 'artifacts': artifacts,
        'monitoring_inference_performed': False, 'runtime': {'sklearn': sklearn.__version__},
        'training': {**plan['budget'], 'total_new_fits': 51, 'elapsed_seconds': time.monotonic() - started}})
    print({'selected': selected, 'oof': {key: value['accuracy'] for key, value in oof.items()}}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
