"""Read-only readiness check for the three saved defense models and portable demo."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def check_release100(root):
    """A partial collection is optional; a claimed completed release must verify."""
    release = Path(root) / 'data/position_dataset_100/models'
    if not any((release / name).exists() for name in ['evaluation/complete.json', 'verification.json']):
        return []
    from models_100_replay import load_registry100
    try:
        load_registry100(root)
    except (OSError, ValueError) as error:
        return ['Invalid completed 100-demo release: ' + str(error)]
    return []


def check(include_neural=True):
    failures = []
    report = json.loads((ROOT / 'defense_release.json').read_text(encoding='utf-8'))
    for module in ['streamlit', 'pandas', 'numpy', 'sklearn', 'joblib', 'pyarrow', 'altair']:
        if importlib.util.find_spec(module) is None:
            failures.append('Missing package: ' + module)
    if include_neural and importlib.util.find_spec('tensorflow') is None:
        failures.append('MLP needs TensorFlow: python -m pip install -r requirements-neural.txt -c model_constraints.txt')
    for model in report['models'].values():
        for relative, expected in model['artifacts'].items():
            source = ROOT / relative
            if not source.is_file():
                failures.append('Missing model file: ' + relative)
                continue
            with source.open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != expected:
                failures.append('Changed saved artifact: ' + relative)
    sample = ROOT / 'data/sample_replay'
    for name in ['index.json', 'radar.png', 'equipment.parquet', 'equipment_manifest.json']:
        if not (sample / name).is_file():
            failures.append('Missing sample: ' + name)
    index_path = sample / 'index.json'
    if index_path.is_file():
        try:
            sample_index = json.loads(index_path.read_text(encoding='utf-8'))
            rounds = sample_index['rounds']
            if not rounds or sample_index['default_round'] not in [item['round'] for item in rounds]:
                failures.append('Sample index has no valid default round')
            for item in rounds:
                if not (sample / item['file']).is_file():
                    failures.append('Missing sample round: ' + item['file'])
        except (ValueError, KeyError, TypeError) as error:
            failures.append('Invalid sample index: ' + str(error))
    for relative in ['mirage_zones.json', 'replay_ui.html',
                     'data/position_dataset_70/tactical/tuning/monitoring_evaluation.json',
                     'data/position_dataset_70/tactical/hgb_regularized/comparison.json',
                     'data/position_dataset_70/position_demos.json',
                     'data/position_dataset_70/events/events.parquet',
                     'data/position_dataset_70/events/event_manifest.json']:
        if not (ROOT / relative).is_file():
            failures.append('Missing runtime data: ' + relative)
    failures.extend(check_release100(ROOT))
    full_sample = ROOT / 'data/sample_full_match'
    if full_sample.is_dir():
        try:
            from demo_import import local_import_metadata
            full_index = json.loads((full_sample / 'index.json').read_text(encoding='utf-8'))
            metadata = local_import_metadata(full_sample, full_index)
            if metadata['rounds'] != 20:
                failures.append('Full demonstration match does not contain20 rounds')
        except (OSError, ValueError, KeyError, TypeError) as error:
            failures.append('Invalid full demonstration match: ' + str(error))
    if failures:
        print('NOT READY\n' + '\n'.join(failures))
        return 1
    print('READY: LR, regularized HGB' + (', MLP' if include_neural else '') +
          '; saved model hashes match; demonstration files exist. No training required.')
    print('Open START_PROJECT.cmd or run: .venv\\Scripts\\python.exe -m streamlit run app.py')
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--without-neural', action='store_true', help='Check the LR/HGB fallback without TensorFlow')
    arguments = parser.parse_args()
    sys.exit(check(not arguments.without_neural))
