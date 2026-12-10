"""Descriptive causal start-of-prediction rules on frozen HGB predictions.

No fit, threshold search, model selection or change to replay behaviour. The
same predictions are scored on declared subsets with coverage reported.
"""

from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tuning_common import ROOT, METADATA, digest, evaluate, read_json, round_weights, write_json

OUT = ROOT / 'reports/2026-12-06/hgb_diagnostics'
STATE_PATH = ROOT / 'data/position_dataset_70/tactical/position_states.parquet'
EVENT_PATH = ROOT / 'data/position_dataset_70/events/events.parquet'
OLD = ROOT / 'data/position_dataset_70/tactical/hgb'
NEW = ROOT / 'data/position_dataset_70/interactions/hgb_ablation'
ROUND_KEYS = ['demo_sha256', 'round']
SAFE_EVENT_TYPES = {'START', 'DAMAGE', 'KILL', 'GRENADE_THROW', 'BLIND', 'SMOKE_START',
                    'FIRE_START', 'BOMB_DROP', 'BOMB_PICKUP', 'BOMB_PLANT',
                    'BOMB_BEGIN_PLANT', 'BOMB_ABORT_PLANT'}
RULES = [
    {'id': 'all', 'label': 'Все состояния', 'definition': 'All original snapshots'},
    {'id': 'after20', 'label': 'После 20 с', 'definition': 'elapsed > 20 seconds; earliest sampled state is normally 25s'},
    {'id': 'first_event', 'label': 'После первого события',
     'definition': 'First observed non-START event in this round; includes utility and C4 events'},
    {'id': 'first_combat', 'label': 'После первого урона/убийства',
     'definition': 'First DAMAGE or KILL in this round'},
    {'id': 'first_kill', 'label': 'После первого убийства', 'definition': 'First KILL in this round'},
]
VARIANTS = {'baseline': OLD, 'interactions': NEW / 'interactions', 'motion': NEW / 'motion'}
COHORTS = {'oof': ('train', 'validation_predictions.parquet'),
           'monitoring9': ('test', 'test_predictions.parquet'),
           'reused5': ('holdout', 'reused5_predictions.parquet')}


def first_events(events, rule):
    if rule == 'first_event':
        filtered = events[events.event_type.ne('START')]
    elif rule == 'first_combat':
        filtered = events[events.event_type.isin(['DAMAGE', 'KILL'])]
    elif rule == 'first_kill':
        filtered = events[events.event_type.eq('KILL')]
    else:
        return pd.DataFrame(columns=ROUND_KEYS + ['tick', 'elapsed', 'event_type'])
    # Same-tick types are only a stable description, not recovered subtick order.
    return filtered.sort_values(['tick', 'event_type'], kind='stable').drop_duplicates(ROUND_KEYS)


def gate_mask(states, events, rule):
    """A gate opens only once its event tick has actually been reached."""
    if rule == 'all':
        return np.ones(len(states), dtype=bool)
    if rule == 'after20':
        return states.elapsed.to_numpy() > 20
    if rule not in {'first_event', 'first_combat', 'first_kill'}:
        raise ValueError(f'Unknown fixed gate: {rule}')
    first = first_events(events, rule)
    lookup = first.set_index(ROUND_KEYS).tick
    keys = pd.MultiIndex.from_frame(states[ROUND_KEYS])
    ticks = lookup.reindex(keys).to_numpy(dtype=float)
    return np.isfinite(ticks) & (states.tick.to_numpy() >= ticks)


def summary(values):
    a = np.asarray(values, dtype=float)
    if len(a) == 0:
        return {'n': 0, 'min': None, 'p25': None, 'median': None, 'p75': None, 'p90': None, 'max': None}
    return {'n': len(a), **{key: float(value) for key, value in zip(
        ['min', 'p25', 'median', 'p75', 'p90', 'max'], np.quantile(a, [0, .25, .5, .75, .9, 1]))}}


def score(states, probability):
    if len(states) == 0:
        return None
    return evaluate(states.ct_win, probability, round_weights(states))


def gate_metrics(frame, probability, mask):
    total_rounds = len(frame[ROUND_KEYS].drop_duplicates())
    retained = frame.loc[mask].copy()
    rejected = frame.loc[~mask].copy()
    early = frame.elapsed.to_numpy() < 20
    incorrect = (probability >= .5) != frame.ct_win.to_numpy()
    first = retained.sort_values('tick', kind='stable').drop_duplicates(ROUND_KEYS)
    first_indices = first.index.to_numpy()
    covered_rounds = len(first)
    early_total = int(early.sum())
    early_errors = int((early & incorrect).sum())
    return {
        'metrics': score(retained, probability[mask]),
        'excluded_metrics': score(rejected, probability[~mask]),
        'states': int(mask.sum()), 'excluded_states': int((~mask).sum()),
        'coverage': float(mask.mean()), 'covered_rounds': covered_rounds,
        'total_rounds': total_rounds, 'round_coverage': covered_rounds / total_rounds,
        'early_definition': 'elapsed < 20 seconds',
        'early_states_total': early_total, 'early_states_retained': int((early & mask).sum()),
        'early_states_excluded_fraction': float((early & ~mask).sum() / early_total) if early_total else None,
        'early_errors_total': early_errors, 'early_errors_retained': int((early & mask & incorrect).sum()),
        'early_errors_excluded_fraction': float((early & ~mask & incorrect).sum() / early_errors) if early_errors else None,
        'first_eligible': {'metrics': score(first, probability[first_indices]),
                           'rounds': covered_rounds, 'elapsed_seconds': summary(first.elapsed.to_numpy())},
        'correct_retained': int((mask & ~incorrect).sum()), 'errors_retained': int((mask & incorrect).sum()),
        'correct_excluded': int((~mask & ~incorrect).sum()), 'errors_excluded': int((~mask & incorrect).sum()),
    }


def trigger_summary(frame, events, rule):
    if rule in {'all', 'after20'}:
        return {'event_based': False, 'elapsed_condition': 'all' if rule == 'all' else '>20'}
    first = first_events(events, rule)
    valid_rounds = pd.MultiIndex.from_frame(frame[ROUND_KEYS].drop_duplicates())
    first = first[pd.MultiIndex.from_frame(first[ROUND_KEYS]).isin(valid_rounds)]
    return {'event_based': True, 'rounds_with_trigger': len(first),
            'elapsed_seconds': summary(first.elapsed.to_numpy()),
            'event_types': {str(k): int(v) for k, v in first.event_type.value_counts().items()},
            'before20_fraction': float(first.elapsed.lt(20).mean()) if len(first) else None,
            'same_tick_policy': 'All events with event.tick <= state.tick are observed; no subtick ordering claim'}


def self_checks():
    s = pd.DataFrame({'demo_sha256': ['a', 'a', 'a', 'a', 'b'], 'round': [1, 1, 1, 2, 1],
                      'tick': [0, 10, 20, 30, 20], 'elapsed': [0, 10, 20, 0, 20]})
    e = pd.DataFrame({'demo_sha256': ['a', 'a', 'a'], 'round': [1, 1, 1],
                      'tick': [0, 5, 15], 'elapsed': [0, 5, 15], 'event_type': ['START', 'GRENADE_THROW', 'KILL']})
    checks = {}
    checks['START_does_not_open_gate'] = gate_mask(s, e, 'first_event').tolist() == [False, True, True, False, False]
    checks['round_and_demo_isolation'] = gate_mask(s, e, 'first_kill').tolist() == [False, False, True, False, False]
    future = pd.DataFrame([{'demo_sha256': 'a', 'round': 2, 'tick': 100, 'elapsed': 70, 'event_type': 'KILL'}])
    checks['future_event_does_not_open_current_gate'] = np.array_equal(
        gate_mask(s, e, 'first_kill'), gate_mask(s, pd.concat([e, future]), 'first_kill'))
    equal = pd.DataFrame([{'demo_sha256': 'a', 'round': 1, 'tick': 10, 'elapsed': 10, 'event_type': 'DAMAGE'}])
    checks['same_tick_is_observed'] = gate_mask(s.iloc[[1]], equal, 'first_combat').tolist() == [True]
    checks['after20_strict_boundary'] = gate_mask(s, e, 'after20').tolist() == [False] * len(s)
    checks['future_fields_never_read'] = np.array_equal(gate_mask(s, e, 'first_event'),
        gate_mask(s, pd.concat([e, future.assign(winner='CT', reason='future')]), 'first_event'))
    if not all(checks.values()):
        raise AssertionError(checks)
    return checks


def plot(report):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    labels = ['Все', '>20 с', '1-е событие', '1-й урон/kill', '1-й kill']
    titles = {'oof': 'OOF: 56 обучающих демо', 'monitoring9': '9 контрольных демо', 'reused5': '5 контрольных демо'}
    for ax, cohort in zip(axes, COHORTS):
        records = report['cohorts'][cohort]['models']['baseline']['rules']
        values = [records[r['id']]['metrics']['accuracy'] * 100 for r in RULES]
        coverage = [records[r['id']]['coverage'] * 100 for r in RULES]
        bars = ax.bar(np.arange(len(RULES)), values, color=['#94a3b8', '#fbbf24', '#38bdf8', '#34d399', '#a78bfa'])
        ax.bar_label(bars, labels=[f'{v:.2f}%' for v in values], padding=4, fontsize=9)
        for i, cov in enumerate(coverage):
            ax.text(i, 4, f'охват\n{cov:.0f}%', ha='center', va='bottom', fontsize=8)
        ax.set(xticks=np.arange(len(RULES)), xticklabels=labels, ylim=(0, 100), title=titles[cohort])
        ax.tick_params(axis='x', labelrotation=20)
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Accuracy на оставленных состояниях, %')
    fig.suptitle('HGB136: когда начинать показывать прогноз', fontsize=16)
    fig.text(.5, .025, 'Модель и прогнозы не менялись. Рост точности на подмножестве сопровождается меньшим охватом.\n'
             'Оба контрольных набора уже использовались; правила не выбраны по их результатам.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .12, 1, .94))
    fig.savefig(OUT / 'event_gates.png', dpi=170)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'event_gates.json').exists():
        raise ValueError('Completed diagnostic exists; preserve it')
    checks = self_checks()
    sources = [STATE_PATH, EVENT_PATH, ROOT / 'diagnose_event_gates.py',
               NEW / 'comparison.json', ROOT / 'data/position_dataset_70/events/event_manifest.json']
    for directory in VARIANTS.values():
        sources.extend(directory / name for _, name in COHORTS.values())
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in sources}
    states, events = pd.read_parquet(STATE_PATH), pd.read_parquet(EVENT_PATH)
    if not set(events.event_type) <= SAFE_EVENT_TYPES:
        raise ValueError('Unexpected/possibly terminal event type')
    if not states.groupby('demo_sha256').split.nunique().eq(1).all():
        raise ValueError('Split leakage')
    split_lookup = states.groupby('demo_sha256').split.first()
    if not events.split.eq(events.demo_sha256.map(split_lookup)).all():
        raise ValueError('Event/state split mismatch')
    previous = read_json(NEW / 'comparison.json')
    cohorts, csv_rows = {}, []
    for cohort, (split, filename) in COHORTS.items():
        frame = states[states.split.eq(split)].reset_index(drop=True)
        local_events = events[events.split.eq(split)]
        masks = {r['id']: gate_mask(frame, local_events, r['id']) for r in RULES}
        result = {'split': split, 'states': len(frame), 'rounds': len(frame[ROUND_KEYS].drop_duplicates()),
                  'demos': int(frame.demo_sha256.nunique()),
                  'trigger_summary': {r['id']: trigger_summary(frame, local_events, r['id']) for r in RULES},
                  'models': {}}
        for variant, directory in VARIANTS.items():
            saved = pd.read_parquet(directory / filename)
            pd.testing.assert_frame_equal(saved[METADATA], frame[METADATA], check_exact=True)
            probability = saved.ct_probability.to_numpy(dtype=float)
            if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
                raise ValueError('Invalid probability')
            rules = {r['id']: gate_metrics(frame, probability, masks[r['id']]) for r in RULES}
            section = {'oof': 'oof_models', 'monitoring9': 'monitoring9_models', 'reused5': 'models'}[cohort]
            for metric in ['accuracy', 'brier', 'round_weighted_brier']:
                if not np.isclose(rules['all']['metrics'][metric], previous[section][variant][metric], rtol=0, atol=1e-14):
                    raise ValueError('Unfiltered score changed')
            for rule, details in rules.items():
                metrics, first = details['metrics'], details['first_eligible']['metrics']
                csv_rows.append({'cohort': cohort, 'variant': variant, 'rule': rule,
                    'accuracy': metrics['accuracy'], 'brier': metrics['brier'],
                    'round_weighted_accuracy': metrics['round_weighted_accuracy'],
                    'round_weighted_brier': metrics['round_weighted_brier'],
                    'state_coverage': details['coverage'], 'states': details['states'],
                    'round_coverage': details['round_coverage'], 'rounds': details['covered_rounds'],
                    'first_eligible_accuracy': first['accuracy'], 'first_eligible_brier': first['brier'],
                    'early_states_retained': details['early_states_retained'],
                    'early_errors_retained': details['early_errors_retained'],
                    'accuracy_change_pp': 100 * (metrics['accuracy'] - rules['all']['metrics']['accuracy'])})
            result['models'][variant] = {'rules': rules}
        cohorts[cohort] = result
    checks.update({'all_45_prediction_subsets_scored': len(csv_rows) == 45,
                   'all_unfiltered_metrics_match_saved_comparison': True,
                   'all_prediction_metadata_exact': True, 'no_terminal_event_types': True,
                   'events_and_states_same_split': True})
    for relative, expected in hashes.items():
        if digest(ROOT / relative) != expected:
            raise ValueError(f'Source changed during diagnostic: {relative}')
    checks['all_input_hashes_unchanged'] = True
    report = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
              'policy': 'Fixed causal display rules per round; no model refitting, no threshold search or deployment selection',
              'fixed_rules': RULES, 'source_hashes': hashes, 'cohorts': cohorts, 'checks': checks,
              'fresh_holdout': False, 'changes_prediction_values': False, 'changes_application_behaviour': False,
              'limits': ['A retained-subset accuracy is not a new all-states model accuracy.',
                         'First eligible snapshot is one prediction per covered round and differs from all retained snapshots.',
                         'Predictions and snapshots are sampled at5s; event-triggered immediate inference is not measured.',
                         'Same-tick events are all observed; subtick physical order is unavailable.',
                         'OOF and both monitoring cohorts were reused; no new independent test or significance claim.']}
    pd.DataFrame(csv_rows).to_csv(OUT / 'event_gates.csv', index=False, encoding='utf-8-sig')
    plot(report)
    write_json(OUT / 'event_gates.json', report)
    print(pd.DataFrame(csv_rows).query("variant == 'baseline'")[['cohort', 'rule', 'accuracy', 'state_coverage', 'first_eligible_accuracy', 'early_errors_retained']].to_string(index=False))
    print({'checks': len(checks), 'all_passed': all(checks.values())})


if __name__ == '__main__':
    main()
