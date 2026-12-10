"""Fixed compact Deep Sets, with inner-demo epoch selection and untouched outer folds."""

import gc
import os
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from tuning_common import (ROOT, METADATA, digest, evaluate, load_context,
    prediction_rows, read_json, round_weights, select_candidate, write_json)

DATA = ROOT / 'data/position_dataset_70/deep_sets'
OUT = DATA / 'experiment'
ARCHIVE = ROOT / 'data/history/before_deep_sets'
OLD_HEIGHT = ROOT / 'data/position_dataset_70/height/hgb_experiment'
BASELINES = {'hgb': ROOT / 'data/position_dataset_70/tactical/hgb',
             'lr': ROOT / 'data/position_dataset_70/tactical/tuning/classic'}
ORDER = ['hgb', 'lr', 'deep_sets']
LABELS = {'hgb': 'HGB · 136 признаков', 'lr': 'Логистическая регрессия · 136 признаков',
          'deep_sets': 'Deep Sets · отдельные игроки + состояние'}
ALGORITHMS = {'hgb': 'HistGradientBoosting', 'lr': 'Логистическая регрессия', 'deep_sets': 'Deep Sets'}
CONFIG = {'player_widths': [32, 32], 'global_width': 32, 'head_width': 32,
          'dropout': .1, 'l2': .0001}
SETTINGS = {'learning_rate': .001, 'batch_size': 256, 'max_epochs': 40, 'patience': 7,
            'inner_validation_fraction': .2, 'inner_split_seed_offset': 4200,
            'seed': 42, 'threads': 4}


def preserve():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'baseline_preservation.json'
    if path.exists():
        assert_preserved()
        return
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for name in ['experiment_history.json', 'experiment_history.png']:
        source, target = ROOT / name, ARCHIVE / name
        if target.exists() and digest(source) != digest(target):
            raise ValueError('Existing history archive differs')
        if not target.exists():
            shutil.copy2(source, target)
    artifacts = read_json(OLD_HEIGHT / 'baseline_preservation.json')['artifacts'].copy()
    for folder in [OLD_HEIGHT.parent, ARCHIVE]:
        for item in folder.rglob('*'):
            if item.is_file():
                artifacts[item.relative_to(ROOT).as_posix()] = digest(item)
    for relative, expected in artifacts.items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Old artifact already changed: ' + relative)
    write_json(path, {'artifacts': artifacts,
        'prior_history_runs': len(read_json(ROOT / 'experiment_history.json')['runs'])})


def assert_preserved():
    for relative, expected in read_json(OUT / 'baseline_preservation.json')['artifacts'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Old artifact changed: ' + relative)


def load_data():
    from deep_sets import load_raw
    context = load_context()
    states = pd.read_parquet(context.states_path)
    metadata = pd.read_parquet(DATA / 'metadata.parquet')
    pd.testing.assert_frame_equal(states[METADATA], metadata, check_exact=True)
    raw = load_raw(DATA / 'player_data.npz')
    if len(raw['state']) != len(states):
        raise ValueError('Player array and state rows differ')
    np.testing.assert_array_equal(raw['state'], states[context.features].to_numpy(np.float32))
    global_train = np.flatnonzero(states.split.eq('train').to_numpy())
    pd.testing.assert_frame_equal(states.iloc[global_train].reset_index(drop=True), context.train, check_exact=True)
    raw_train = {key: value[global_train] for key, value in raw.items()}
    return context, states, raw, raw_train


def assert_inputs(plan, expected_sha=None):
    if (read_json(OUT / 'plan.json') != plan
            or expected_sha is not None and digest(OUT / 'plan.json') != expected_sha):
        raise ValueError('Frozen experiment plan changed')
    for relative, expected in plan['inputs'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Frozen input changed: ' + relative)


def freeze_plan(context, tf):
    paths = [context.states_path, context.plan_path, context.manifest_path,
        DATA / 'player_data.npz', DATA / 'metadata.parquet', DATA / 'feature_manifest.json',
        DATA / 'data_validation.json', ROOT / 'deep_sets.py', ROOT / 'build_deep_sets_dataset.py',
        ROOT / 'train_deep_sets.py', ROOT / 'tuning_common.py', ROOT / 'train_position_model.py',
        ROOT / 'data/position_dataset_70/equipment/player_equipment.parquet']
    train, folds = context.train, []
    selections = {key: read_json(directory / 'selection.json') for key, directory in BASELINES.items()}
    for directory in BASELINES.values():
        paths.extend(directory / name for name in ['selection.json', 'position_model.joblib',
            'validation_predictions.parquet', 'test_predictions.parquet', 'reused5_predictions.parquet'])
    for number, (fit, val) in enumerate(context.splits(), 1):
        names, validation_names = sorted(train.iloc[fit].demo_filename.unique()), sorted(train.iloc[val].demo_filename.unique())
        baseline_folders = {}
        for key, directory in BASELINES.items():
            folder = directory / 'candidates' / selections[key]['selected_candidate'] / f'fold_{number}'
            record = read_json(folder / 'history.json')
            saved = pd.read_parquet(folder / 'validation_predictions.parquet')
            if (saved.row_index.tolist() != val.tolist() or record['train_demos'] != names
                    or record['validation_demos'] != validation_names):
                raise ValueError('Baseline folds differ: ' + key)
            pd.testing.assert_frame_equal(saved[METADATA].reset_index(drop=True), train.iloc[val][METADATA].reset_index(drop=True), check_exact=True)
            baseline_folders[key] = folder.relative_to(ROOT).as_posix()
            paths.extend([folder / 'history.json', folder / 'validation_predictions.parquet'])
        splitter = GroupShuffleSplit(n_splits=1, test_size=SETTINGS['inner_validation_fraction'],
                                    random_state=SETTINGS['inner_split_seed_offset'] + number)
        inner_fit, inner_val = next(splitter.split(np.zeros(len(fit)), groups=train.iloc[fit].demo_filename))
        inner_fit, inner_val = fit[inner_fit], fit[inner_val]
        if (set(train.iloc[inner_fit].demo_filename) & set(train.iloc[inner_val].demo_filename)
                or set(inner_fit) | set(inner_val) != set(fit)):
            raise ValueError('Inner demo grouping invalid')
        folds.append({'fold': number, 'fit_row_indices': fit.tolist(), 'validation_row_indices': val.tolist(),
            'train_demos': names, 'validation_demos': validation_names,
            'inner_fit_row_indices': inner_fit.tolist(), 'inner_validation_row_indices': inner_val.tolist(),
            'inner_train_demos': sorted(train.iloc[inner_fit].demo_filename.unique()),
            'inner_validation_demos': sorted(train.iloc[inner_val].demo_filename.unique()),
            'baseline_folders': baseline_folders})
    plan = {'schema_version': 1, 'experiment': 'deep_sets', 'config': CONFIG, 'settings': SETTINGS,
        'variant_order': ORDER, 'counts': context.counts, 'folds': folds,
        'inputs': {path.relative_to(ROOT).as_posix(): digest(path) for path in paths},
        'baseline_selections': {key: value['selected_candidate'] for key, value in selections.items()},
        'runtime': {'tensorflow': tf.__version__, 'keras': tf.keras.__version__, 'numpy': np.__version__},
        'threshold': .5, 'parameter_search': False, 'monitoring_used_for_selection': False,
        'fresh_holdout': False, 'all_original_states_kept': True, 'baseline_predictions_reused': True,
        'epoch_policy': 'inner GroupShuffleSplit(20% demos,seed4200+fold); maximize inner accuracy then lower round-weighted Brier; patience7/max40; refit all outer training from scratch for selected epochs; final median five inner epochs',
        'preprocessing': 'numeric/scaler and weapon vocabulary fit only on alive players of fitting partition; global scaler only fitting states; unseen weapon=UNK; no IDs or names',
        'weights': 'inverse states per round, mean-one within each fitting partition',
        'selection_policy': 'single fixed architecture; compare pooled OOF accuracy, round-weighted Brier then hgb/lr/deep_sets order; do not select epochs on outer OOF',
        'budget': {'inner_selection_fits': 5, 'outer_refits': 5, 'final_fits': 1, 'total_new_fits': 11},
        'continuation_criterion': {'accuracy_gain_pp_over_best_baseline': 1., 'positive_folds_minimum': 3,
                                   'require_brier_no_worse': True},
        'limitations': ['Controls9/5 and old OOF were inspected before; not new independent testing.',
            'One fixed small network and one initialization per fold; no claim about all Deep Sets models.',
            'Deep Sets changes input representation and network capacity; this is not a matched-capacity causal ablation.',
            'Player positions are spectator information, not visibility or navigation through walls.',
            'Continuation threshold is an engineering decision, not proof of statistical significance.']}
    path = OUT / 'plan.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('Frozen plan differs')
    write_json(path, plan)
    return plan


def training_step(model, tf, learning_rate):
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    optimizer.build(model.trainable_variables)
    @tf.function(reduce_retracing=True)
    def step(inputs, y, weights):
        with tf.GradientTape() as tape:
            p = model(inputs, training=True)
            losses = tf.keras.losses.binary_crossentropy(y[:, None], p)
            loss = tf.reduce_mean(losses * weights)
            if model.losses:
                loss += tf.add_n(model.losses)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss
    return step


def fit_epochs(model, inputs, y, weights, tf, seed, *, epochs, validating=None, label=''):
    from deep_sets import prediction_function, predict_inputs
    step = training_step(model, tf, SETTINGS['learning_rate'])
    predictor = prediction_function(model, tf)
    history, best_epoch, best_accuracy, best_brier, best_weights, stale = [], 0, -1., float('inf'), None, 0
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        order = np.random.default_rng(seed + epoch).permutation(len(y))
        total = 0.
        for start in range(0, len(y), SETTINGS['batch_size']):
            ix = order[start:start + SETTINGS['batch_size']]
            loss = float(step({k: v[ix] for k, v in inputs.items()}, y[ix], weights[ix]).numpy())
            if not np.isfinite(loss):
                raise ValueError('Nonfinite Deep Sets loss')
            total += loss * len(ix)
        row = {'epoch': epoch, 'weighted_training_loss_with_l2': total / len(y)}
        if validating is not None:
            val_inputs, frame = validating
            p = predict_inputs(val_inputs, predictor, SETTINGS['batch_size'])
            scores = evaluate(frame.ct_win, p, round_weights(frame))
            accuracy, brier = scores['accuracy'], scores['round_weighted_brier']
            row.update(validation_accuracy=accuracy, validation_round_weighted_brier=brier)
            better = accuracy > best_accuracy + 1e-12 or abs(accuracy - best_accuracy) <= 1e-12 and brier < best_brier - 1e-6
            if better:
                best_epoch, best_accuracy, best_brier, best_weights, stale = epoch, accuracy, brier, model.get_weights(), 0
            else:
                stale += 1
        history.append(row)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs or stale >= SETTINGS['patience']:
            print(f'{label} epoch{epoch}: loss={row["weighted_training_loss_with_l2"]:.5f}' +
                  (f' inner_accuracy={best_accuracy:.5f}, best_epoch={best_epoch}' if validating is not None else ''), flush=True)
        if validating is not None and stale >= SETTINGS['patience']:
            break
    if validating is not None:
        model.set_weights(best_weights)
    return {'epochs': history, 'epochs_trained': len(history),
        'selected_epochs': best_epoch if validating is not None else epochs,
        'elapsed_seconds': time.monotonic() - started,
        'validation_used_for_stopping': validating is not None}


def fitted_checkpoint(folder, raw_train, train, fit, val, tf, plan, plan_sha, fold, *, inner=False, epochs=None):
    from deep_sets import (fit_preprocessor, transform, save_preprocessor, make_model,
                          prediction_function, predict_inputs)
    folder.mkdir(parents=True, exist_ok=True)
    common = {'fold': fold, 'kind': 'inner_epoch_selection' if inner else 'outer_refit',
        'plan_sha256': plan_sha, 'fit_row_indices': list(map(int, fit)),
        'validation_row_indices': list(map(int, val)),
        'train_demos': sorted(train.iloc[fit].demo_filename.unique()),
        'validation_demos': sorted(train.iloc[val].demo_filename.unique()),
        'fixed_epochs': epochs, 'seed': 42 + fold}
    if (folder / 'history.json').exists():
        record = read_json(folder / 'history.json')
        if any(record[key] != value for key, value in common.items()):
            raise ValueError('Checkpoint contract changed')
        for name, sha in record['artifacts'].items():
            if digest(folder / name) != sha:
                raise ValueError('Checkpoint artifact changed')
        return record
    # An outer folder can already contain its completed inner epoch-selection fit.
    if any(item.name != 'inner' for item in folder.iterdir()):
        raise ValueError('Incomplete checkpoint exists; refuse silent overwrite')
    tf.keras.backend.clear_session()
    gc.collect()
    preprocessing = fit_preprocessor(raw_train, np.asarray(fit))
    save_preprocessor(preprocessing, folder)
    x_fit = transform(raw_train, preprocessing, np.asarray(fit))
    x_val = transform(raw_train, preprocessing, np.asarray(val))
    model = make_model(tf, x_fit['players'].shape[-1], seed=42 + fold, config=plan['config'])
    result = fit_epochs(model, x_fit, train.iloc[fit].ct_win.to_numpy(np.float32),
        round_weights(train.iloc[fit]).astype(np.float32), tf, 42 + fold,
        epochs=SETTINGS['max_epochs'] if inner else epochs,
        validating=(x_val, train.iloc[val].reset_index(drop=True)) if inner else None,
        label=f'fold{fold}/' + ('inner' if inner else 'outer'))
    predictor = prediction_function(model, tf)
    p_fit, p_val = predict_inputs(x_fit, predictor), predict_inputs(x_val, predictor)
    model.save(folder / 'model.keras')
    prediction_rows(train.iloc[fit], p_fit, fit).to_parquet(folder / 'train_predictions.parquet', index=False)
    prediction_rows(train.iloc[val], p_val, val).to_parquet(folder / 'validation_predictions.parquet', index=False)
    record = {**common, **result, 'parameter_count': model.count_params(),
        'player_input_width': x_fit['players'].shape[-1],
        'train': evaluate(train.iloc[fit].ct_win, p_fit, round_weights(train.iloc[fit])),
        'validation': evaluate(train.iloc[val].ct_win, p_val, round_weights(train.iloc[val])),
        'artifacts': {item.name: digest(item) for item in folder.iterdir() if item.is_file()}}
    assert_inputs(plan, plan_sha)
    write_json(folder / 'history.json', record)
    return record


def final_fit(raw_train, train, tf, plan, plan_sha, epochs):
    from deep_sets import (fit_preprocessor, transform, save_preprocessor, make_model,
                          prediction_function, predict_inputs)
    folder = OUT / 'deep_sets'
    folder.mkdir(exist_ok=True)
    common = {'plan_sha256': plan_sha, 'fixed_epochs': epochs, 'seed': 42,
              'train_demos': sorted(train.demo_filename.unique()), 'kind': 'final_fit'}
    if (folder / 'training.json').exists():
        record = read_json(folder / 'training.json')
        if any(record[key] != value for key, value in common.items()):
            raise ValueError('Final checkpoint contract differs')
        for name, sha in record['artifacts'].items():
            if digest(folder / name) != sha:
                raise ValueError('Final artifact changed')
        return record
    if any(folder.iterdir()):
        raise ValueError('Incomplete final checkpoint exists; preserve it')
    tf.keras.backend.clear_session()
    gc.collect()
    preprocessing = fit_preprocessor(raw_train, np.arange(len(train)))
    save_preprocessor(preprocessing, folder)
    inputs = transform(raw_train, preprocessing)
    model = make_model(tf, inputs['players'].shape[-1], seed=42, config=plan['config'])
    result = fit_epochs(model, inputs, train.ct_win.to_numpy(np.float32),
        round_weights(train).astype(np.float32), tf, 42, epochs=epochs, label='final')
    p = predict_inputs(inputs, prediction_function(model, tf))
    model.save(folder / 'model.keras')
    prediction_rows(train, p).to_parquet(folder / 'train_predictions.parquet', index=False)
    record = {**common, **result, 'parameter_count': model.count_params(),
        'player_input_width': inputs['players'].shape[-1],
        'train': evaluate(train.ct_win, p, round_weights(train)),
        'artifacts': {item.name: digest(item) for item in folder.iterdir() if item.is_file()}}
    assert_inputs(plan, plan_sha)
    write_json(folder / 'training.json', record)
    return record


def main():
    if (OUT / 'training_complete.json').exists():
        raise ValueError('Training already complete; preserve results')
    preserve()
    context, states, raw, raw_train = load_data()
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import tensorflow as tf
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.experimental.enable_op_determinism()
    plan = freeze_plan(context, tf)
    plan_sha = digest(OUT / 'plan.json')
    assert_inputs(plan, plan_sha)
    train, records = context.train, []
    started = time.monotonic()
    oof = np.full(len(train), np.nan)
    for spec in plan['folds']:
        number = spec['fold']
        folder = OUT / f'fold_{number}'
        inner = fitted_checkpoint(folder / 'inner', raw_train, train,
            spec['inner_fit_row_indices'], spec['inner_validation_row_indices'], tf, plan, plan_sha, number, inner=True)
        record = fitted_checkpoint(folder, raw_train, train,
            spec['fit_row_indices'], spec['validation_row_indices'], tf, plan, plan_sha, number, epochs=inner['selected_epochs'])
        saved = pd.read_parquet(folder / 'validation_predictions.parquet')
        oof[spec['validation_row_indices']] = saved.ct_probability.to_numpy()
        records.append(record)
    if not np.isfinite(oof).all():
        raise ValueError('Incomplete OOF predictions')
    prediction_rows(train, oof).to_parquet(OUT / 'validation_predictions.parquet', index=False)
    scores = {}
    for key, directory in BASELINES.items():
        saved = pd.read_parquet(directory / 'validation_predictions.parquet')
        pd.testing.assert_frame_equal(saved[METADATA], train[METADATA], check_exact=True)
        scores[key] = evaluate(train.ct_win, saved.ct_probability.to_numpy(), round_weights(train))
    scores['deep_sets'] = evaluate(train.ct_win, oof, round_weights(train))
    epochs = int(np.median([record['fixed_epochs'] for record in records]))
    selected = select_candidate(scores, ORDER)
    selection = {'plan_sha256': plan_sha, 'selected_variant': selected, 'oof_models': scores,
        'final_epochs': epochs, 'folds': records, 'monitoring_used_for_selection': False,
        'epoch_selection_uses_outer_oof': False, 'threshold': .5,
        'selection_policy': plan['selection_policy']}
    write_json(OUT / 'selection.json', selection)
    final = final_fit(raw_train, train, tf, plan, plan_sha, epochs)
    # These are descriptive training scores; the same saved baselines are not refitted.
    for key, directory in BASELINES.items():
        bundle = joblib.load(directory / 'position_model.joblib')
        if bundle['features'] != context.features:
            raise ValueError('Baseline features changed')
        p = bundle['model'].predict_proba(train[context.features])[:, list(bundle['model'].classes_).index(1)]
        folder = OUT / 'baselines' / key
        folder.mkdir(parents=True, exist_ok=True)
        prediction_rows(train, p).to_parquet(folder / 'train_predictions.parquet', index=False)
        write_json(folder / 'train_metrics.json', evaluate(train.ct_win, p, round_weights(train)))
    assert_inputs(plan, plan_sha)
    assert_preserved()
    training = {'elapsed_seconds': time.monotonic() - started, 'new_fits': 11,
        'inner_selection_fits': 5, 'outer_refits': 5, 'final_fits': 1,
        'final_epochs': epochs, 'fold_epochs': [record['fixed_epochs'] for record in records],
        'parameter_count': final['parameter_count'], 'player_input_width': final['player_input_width'],
        'epoch_selection': plan['epoch_policy'], 'config': plan['config'], 'settings': plan['settings']}
    artifacts = {item.relative_to(ROOT).as_posix(): digest(item) for item in OUT.rglob('*')
                 if item.is_file() and item.name not in {'baseline_preservation.json', 'training_complete.json'}}
    write_json(OUT / 'training_complete.json', {'schema_version': 1, 'experiment': 'deep_sets',
        'plan_sha256': plan_sha, 'monitoring_inference_performed': False,
        'training': training, 'artifacts': artifacts})
    print({'status': 'TRAINING_COMPLETE', 'selected': selected, 'epochs': epochs,
           'accuracy': {key: row['accuracy'] for key, row in scores.items()}, 'training': training}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
