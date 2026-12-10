"""Verify saved ablation models, exact folds/predictions and old-artifact preservation."""

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from train_interaction_hgb import (ROOT, DATA, OUT, OLD, ARCHIVE, ORDER, assert_inputs,
                                   assert_preserved, load_data)
from tuning_common import (METADATA, digest, read_json, write_json, select_candidate,
                           evaluate, round_weights)


def main():
    context, states, train, features, reserved = load_data()
    plan, report = read_json(OUT / 'plan.json'), read_json(OUT / 'comparison.json')
    complete = read_json(OUT / 'training_complete.json')
    assert_inputs(plan)
    assert_preserved()
    checks = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    check('plan and completed experiment hashes', digest(OUT / 'plan.json') == complete['plan_sha256'] == report['plan_sha256'])
    for relative, expected in complete['artifacts'].items():
        check('frozen ' + relative, digest(ROOT / relative) == expected)
    check('same 56/9/5 demos and rows', report['counts'] == context.counts)
    check('OOF selection only', report['monitoring_used_for_selection'] is False and report['fresh_holdout'] is False)
    check('OOF winner reproduced', report['selected_variant'] == select_candidate(report['oof_models'], ORDER))
    check('no new hyperparameter search', report['parameter_search'] is False)
    archived = read_json(ARCHIVE / 'experiment_history.json')
    history = read_json(ROOT / 'experiment_history.json')
    check('history old entries exact', history['runs'][:len(archived['runs'])] == archived['runs'])
    check('exactly two history entries appended', len(history['runs']) == len(archived['runs']) + 2)
    for variant in ORDER:
        directory = OLD if variant == 'baseline' else OUT / variant
        bundle = joblib.load(directory / 'position_model.joblib')
        check(variant + ' feature order', bundle['features'] == features[variant])
        params = bundle['model'].get_params()
        check(variant + ' fixed parameters', all(params[name] == value for name, value in plan['parameters'].items()))
        check(variant + ' no early stopping', not bundle['model'].do_early_stopping_ and bundle['model'].n_iter_ == 200)
        oof = pd.read_parquet(directory / 'validation_predictions.parquet')
        pd.testing.assert_frame_equal(oof[METADATA], train[METADATA], check_exact=True)
        check(variant + ' OOF row order', oof.row_index.tolist() == list(range(len(train))))
        scores = evaluate(train.ct_win, oof.ct_probability, round_weights(train))
        for name in ['accuracy', 'brier', 'round_weighted_brier']:
            check(variant + ' OOF ' + name, np.isclose(scores[name], report['oof_models'][variant][name], atol=1e-14, rtol=0))
        if variant != 'baseline':
            coverage = np.zeros(len(train), dtype=int)
            for number, (fit, val) in enumerate(context.splits(), 1):
                folder = directory / f'fold_{number}'
                fold = read_json(folder / 'history.json')
                check(f'{variant} fold {number} train membership', fold['train_demos'] == sorted(train.iloc[fit].demo_filename.unique()))
                check(f'{variant} fold {number} validation membership', fold['validation_demos'] == sorted(train.iloc[val].demo_filename.unique()))
                check(f'{variant} fold {number} demo separation', set(fold['train_demos']).isdisjoint(fold['validation_demos']))
                saved = pd.read_parquet(folder / 'validation_predictions.parquet')
                check(f'{variant} fold {number} exact indices', saved.row_index.tolist() == val.tolist())
                pd.testing.assert_frame_equal(saved[METADATA].reset_index(drop=True), train.iloc[val][METADATA].reset_index(drop=True), check_exact=True)
                model = joblib.load(folder / 'model.joblib')
                check(f'{variant} fold {number} fixed parameters', all(model.get_params()[name] == value for name, value in plan['parameters'].items()))
                probability = model.predict_proba(train.iloc[val][features[variant]])[:, list(model.classes_).index(1)]
                check(f'{variant} fold {number} stored predictions', np.allclose(probability, saved.ct_probability, atol=1e-14, rtol=0))
                check(f'{variant} fold {number} OOF assembly', np.array_equal(saved.ct_probability.to_numpy(), oof.ct_probability.to_numpy()[val]))
                coverage[val] += 1
            check(variant + ' every training row validated exactly once', (coverage == 1).all())
        for split, field, filename in [('test', 'monitoring9_models', 'test_predictions.parquet'),
                                       ('holdout', 'models', 'reused5_predictions.parquet')]:
            frame = states[states.split.eq(split)].reset_index(drop=True)
            saved = pd.read_parquet(directory / filename)
            pd.testing.assert_frame_equal(saved[METADATA], frame[METADATA], check_exact=True)
            probability = bundle['model'].predict_proba(frame[features[variant]])[:, list(bundle['model'].classes_).index(1)]
            check(f'{variant} {split} checkpoint predictions', np.allclose(probability, saved.ct_probability, atol=1e-14, rtol=0))
            scores = evaluate(frame.ct_win, probability, round_weights(frame))
            for name in ['accuracy', 'brier', 'round_weighted_brier']:
                check(f'{variant} {split} {name}', np.isclose(scores[name], report[field][variant][name], atol=1e-14, rtol=0))
            check(f'{variant} {split} confusion matrix', scores['confusion_matrix'] == report[field][variant]['confusion_matrix'])
        if variant != 'baseline':
            source = directory / 'position_model_metrics.json'
            matching = [run for run in history['runs'] if run['source_file'] == source.relative_to(ROOT).as_posix()]
            check(variant + ' one history entry', len(matching) == 1)
            check(variant + ' history source hash', matching[0]['source_sha256'] == digest(source))
    context.assert_frozen()
    assert_inputs(plan)
    assert_preserved()
    write_json(OUT / 'verification.json', {'passed': True, 'checks': len(checks), 'conditions': checks,
        'old_artifacts_verified': len(read_json(OUT / 'baseline_preservation.json')['artifacts']),
        'plan_sha256': digest(OUT / 'plan.json'), 'comparison_sha256': digest(OUT / 'comparison.json')})
    print({'passed': True, 'checks': len(checks), 'preserved_artifacts': len(read_json(OUT / 'baseline_preservation.json')['artifacts'])})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
