"""Check diagnostic arithmetic, selected map examples and preservation."""

import numpy as np
import pandas as pd

from tuning_common import ROOT, METADATA, digest, read_json, write_json, evaluate, round_weights
from diagnose_event_gates import gate_mask

OUT = ROOT / 'reports/2026-12-06/hgb_diagnostics'
OLD = ROOT / 'data/position_dataset_70/tactical/hgb'
NEW = ROOT / 'data/position_dataset_70/interactions/hgb_ablation'


def main():
    fit = read_json(OUT / 'train_validation.json')
    gates = read_json(OUT / 'event_gates.json')
    cases = read_json(OUT / 'error_cases.json')
    checks = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    for report in [fit, gates, cases]:
        for relative, expected in report['source_hashes'].items():
            check('preserved ' + relative, digest(ROOT / relative) == expected)
    states = pd.read_parquet(ROOT / 'data/position_dataset_70/tactical/position_states.parquet')
    events = pd.read_parquet(ROOT / 'data/position_dataset_70/events/events.parquet')
    training = pd.read_parquet(OUT / 'training_predictions.parquet')
    directories = {'baseline': OLD, 'interactions': NEW / 'interactions', 'motion': NEW / 'motion'}
    for variant, directory in directories.items():
        for cohort, split, filename in [('final_train', 'train', None), ('oof', 'train', 'validation_predictions.parquet'),
                                        ('monitoring9', 'test', 'test_predictions.parquet'),
                                        ('reused5', 'holdout', 'reused5_predictions.parquet')]:
            frame = states[states.split.eq(split)].reset_index(drop=True)
            saved = (training[training.variant.eq(variant)].reset_index(drop=True) if filename is None
                     else pd.read_parquet(directory / filename))
            pd.testing.assert_frame_equal(saved[METADATA], frame[METADATA], check_exact=True)
            p = saved.ct_probability.to_numpy()
            scores = evaluate(frame.ct_win, p, round_weights(frame))
            for metric in ['accuracy', 'brier', 'round_weighted_accuracy', 'round_weighted_brier']:
                check(f'{variant}/{cohort}/{metric}', np.isclose(scores[metric], fit['models'][variant][cohort][metric], atol=1e-14, rtol=0))
            if cohort == 'final_train':
                continue
            for rule in gates['fixed_rules']:
                mask = gate_mask(frame, events, rule['id'])
                row = gates['cohorts'][cohort]['models'][variant]['rules'][rule['id']]
                check(f'{variant}/{cohort}/{rule["id"]} coverage', row['states'] == int(mask.sum()) and np.isclose(row['coverage'], mask.mean()))
                correct = (p >= .5) == frame.ct_win.to_numpy()
                check(f'{variant}/{cohort}/{rule["id"]} numerator', row['correct_retained'] == int((mask & correct).sum()))
                check(f'{variant}/{cohort}/{rule["id"]} full population preserved', row['correct_retained'] + row['correct_excluded'] == int(correct.sum()))
                first = frame.loc[mask].sort_values('tick').drop_duplicates(['demo_sha256', 'round'])
                check(f'{variant}/{cohort}/{rule["id"]} first prediction only', np.isclose(
                    correct[first.index].mean(), row['first_eligible']['metrics']['accuracy'], atol=1e-14, rtol=0))
    for case in cases['cases']:
        frame = states[(states.demo_sha256 == case['demo_sha256']) & (states['round'] == case['round']) & (states.tick == case['tick'])]
        check(case['case_id'] + ' exact state', len(frame) == 1)
        state = frame.iloc[0]
        check(case['case_id'] + ' outcome', case['actual_winner'] == ('CT' if state.ct_win else 'T'))
        check(case['case_id'] + ' wrong prediction', (case['ct_probability'] >= .5) != bool(state.ct_win))
        check(case['case_id'] + ' genuine past first kill', bool(gate_mask(frame.reset_index(drop=True), events, 'first_kill')[0]) == case['after_first_kill'])
        check(case['case_id'] + ' future only marked retrospective', all(e['tick'] > case['tick'] for e in case['after_prediction_events']))
        check(case['case_id'] + ' map integrity', digest(ROOT / case['map_file']) == case['map_sha256'])
        for key, value in case['state_summary'].items():
            check(case['case_id'] + ' state fact ' + key, state[key] == value)
        filename = 'test_predictions.parquet' if case['split'] == 'test' else 'reused5_predictions.parquet'
        for variant, directory in directories.items():
            saved = pd.read_parquet(directory / filename)
            p = saved[(saved.demo_sha256 == case['demo_sha256']) & (saved['round'] == case['round']) & (saved.tick == case['tick'])].ct_probability.iloc[0]
            check(case['case_id'] + ' probability ' + variant, p == case['probabilities'][variant])
    check('history remains19 (no training)', len(read_json(ROOT / 'experiment_history.json')['runs']) == 19)
    write_json(OUT / 'verification.json', {'passed': True, 'checks': len(checks),
        'preserved_prior_files': len(fit['source_hashes']), 'cases': len(cases['cases']),
        'event_subsets': 45, 'history_runs': 19,
        'reports': {name: digest(OUT / name) for name in ['train_validation.json', 'event_gates.json', 'error_cases.json']},
        'verifier_sha256': digest(ROOT / 'verify_hgb_diagnostics.py')})
    print({'passed': True, 'checks': len(checks), 'preserved_files': len(fit['source_hashes']), 'event_subsets': 45, 'maps': len(cases['cases'])})


if __name__ == '__main__':
    main()
