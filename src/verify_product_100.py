"""Verify all three100-demo models on bundled training examples, not controls."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from match_review import build_match_review, export_match_review_html
from models_100_replay import load_registry100, predict100

from project_paths import ROOT


def verify():
    registry = load_registry100(ROOT)
    samples = ('data/sample_replay', 'data/sample_full_match')
    checks = []
    for relative in samples:
        directory = ROOT / relative
        index = json.loads((directory / 'index.json').read_text(encoding='utf-8'))
        for model in registry['main_model_keys']:
            replays = {item['round']: json.loads((directory / item['file']).read_text(encoding='utf-8'))
                       for item in index['rounds']}
            replays = predict100(ROOT, index, replays, model, replay_dir=directory)
            for number, replay in replays.items():
                probabilities = np.array([frame['ct_probability'] for frame in replay['frames']])
                if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
                    raise ValueError(f'Invalid probability: {relative}/{model}/{number}')
                if replay['model_metrics']['dataset_demos'] != 100:
                    raise ValueError('Replay still uses old model metadata')
                after = [frame['ct_probability'] for frame in replay['frames'] if frame['time'] >= replay['outcome_time']]
                if after and len(set(after)) != 1:
                    raise ValueError('Prediction changes after outcome')
            review = build_match_review(index, replays, registry['models'][model]['label'], model_key=model)
            if len(review['rounds']) != len(index['rounds']):
                raise ValueError('Some rounds are absent from the summary')
            if not review['episodes']:
                raise ValueError('No review episodes were produced')
            html = export_match_review_html(review, radar_path=directory / 'radar.png')
            if 'data:image/' not in html:
                raise ValueError('Offline review did not embed its radar')
            checks.append({'sample': relative, 'model': model, 'rounds': len(replays),
                           'episodes': len(review['episodes']), 'bounded_probabilities': True,
                           'outcome_freeze': True, 'offline_radar_embedded': True})
    report = {'passed': True, 'scope': 'Bundled training/demo matches only; no fresh-control inference.',
              'model_revision': registry['_release']['revision'], 'checks': checks}
    destination = ROOT / 'reports/2026-12-07/update_100/evidence/product_verification.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))
    return report


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        verify()
