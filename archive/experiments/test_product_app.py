"""Product navigation and model-switch acceptance, without new-control inference.

Navigation uses an isolated synthetic three-round package. Calibration uses the
real saved70 LR and sample. The ready100 UI uses the hash-verified copied70-weight
fixture from adapter tests; its invented metric badges test routing, not quality.
"""

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest
from threadpoolctl import threadpool_limits

import check_defense
import demo_import
import equipment_replay
import models_100_replay
import test_models_100_replay as fixtures
from defense_view import REPLAY_LABELS
from match_review import build_match_review
from probability_calibration import SigmoidMapper

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / 'data/sample_replay'


def payload(app):
    html = app.get('iframe')[0].proto.srcdoc
    return json.JSONDecoder().raw_decode(html.split('const replay=', 1)[1])[0]


def fake_prediction(root, index, replays, key, **kwargs):
    for number, replay in replays.items():
        active = [f for f in replay['frames'] if f['time'] < replay['outcome_time']]
        p = np.linspace(.8 - number * .03, .15 + number * .03, len(active))
        equipment_replay._apply_probabilities(replay, p)
        replay['model_metrics'] = {'algorithm': key, 'test_accuracy': .7, 'test_brier': .17,
                                   'train_matches': 56, 'test_matches': 9}
    return replays


class ProductApp(unittest.TestCase):
    def setUp(self):
        st.cache_data.clear()
        st.cache_resource.clear()
        self.addCleanup(st.cache_data.clear)
        self.addCleanup(st.cache_resource.clear)

    def test_sample_to_full_match_default_round_summary_jump_and_model_switch(self):
        parent = ROOT / 'data/local_replays'
        with tempfile.TemporaryDirectory(dir=parent, prefix='product_ui_fixture_') as temporary:
            folder = Path(temporary)
            source = folder.name + '.dem'
            original = json.loads((SAMPLE / 'round_2.json').read_text(encoding='utf-8'))
            replays = {}
            for number in (1, 2, 3):
                replay = {**copy.deepcopy(original), 'round': number}
                demo_import._json(folder / f'round_{number}.json', replay)
                replays[number] = replay
            for name in ('radar.png', 'equipment.parquet'):
                shutil.copyfile(SAMPLE / name, folder / name)
            (folder / 'events.parquet').write_bytes(b'UI-only fixture: never read by native inference')
            index = {'map': 'de_mirage', 'source_demo': source, 'source_sha256': 'c' * 64,
                     'import_schema_version': 1, 'default_round': 1,
                     'rounds': [{'round': n, 'file': f'round_{n}.json'} for n in replays]}
            names = ['radar.png', 'equipment.parquet', 'events.parquet', *[r['file'] for r in index['rounds']]]
            demo_import._json(folder / 'import_manifest.json', {'complete': True, 'map': 'de_mirage', 'sha256': 'c' * 64,
                'files_sha256': {name: demo_import.file_sha256(folder / name) for name in names}})
            demo_import._json(folder / 'index.json', index)
            with patch('models_100_replay.available_models100', return_value={}), \
                 patch.object(equipment_replay, 'predict_equipment_match', side_effect=fake_prediction):
                app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=30).run()
                self.assertFalse(app.exception)
                self.assertEqual(app.selectbox(key='replay_round').value, 2)
                self.assertEqual(payload(app)['round'], 2)
                self.assertEqual(app.selectbox(key='defense_replay_model').options, list(REPLAY_LABELS))
                app.selectbox(key='replay_match_choice').set_value(str(folder.resolve())).run()
                self.assertFalse(app.exception)
                self.assertEqual(app.selectbox(key='replay_round').value, 1)
                self.assertEqual(payload(app)['round'], 1)
                app.selectbox(key='replay_round').set_value(3).run()
                app.selectbox(key='defense_replay_model').set_value('HGB с регуляризацией').run()
                self.assertFalse(app.exception)
                self.assertEqual(app.selectbox(key='replay_round').value, 3)
                self.assertEqual(payload(app)['round'], 3)
                app.get('button_group')[0].set_value('Разбор матча').run()
                self.assertFalse(app.exception)
                expected = build_match_review(index, fake_prediction(ROOT, index, copy.deepcopy(replays),
                                               equipment_replay.HGB_REGULARIZED_70), 'HGB с регуляризацией')
                episode = expected['episodes'][0]
                app.button(key='match_review_episode_1').click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state['main_view'], 'Повтор матча')
                self.assertEqual(app.selectbox(key='replay_round').value, episode['round'])
                self.assertEqual(payload(app)['round'], episode['round'])
                self.assertEqual(payload(app)['initial_time'], episode['time'])
                app.selectbox(key='defense_replay_model').set_value('Логистическая регрессия').run()
                self.assertFalse(app.exception)
                self.assertEqual(payload(app)['round'], episode['round'])
                # A one-shot episode seek must not leak into another match.
                app.selectbox(key='replay_match_choice').set_value(str(SAMPLE.resolve())).run()
                self.assertEqual(payload(app)['round'], 2)
                self.assertNotIn('initial_time', payload(app))

    def test_same_filename_imports_select_and_open_the_exact_match(self):
        parent = ROOT / 'data/local_replays'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent, prefix='duplicate_a_') as first, \
             tempfile.TemporaryDirectory(dir=parent, prefix='duplicate_b_') as second:
            jobs = []
            for number, temporary, digest in ((2, first, 'd' * 64), (3, second, 'e' * 64)):
                directory = Path(temporary)
                replay = json.loads((SAMPLE / 'round_2.json').read_text(encoding='utf-8'))
                replay['round'] = number
                demo_import._json(directory / f'round_{number}.json', replay)
                for name in ('radar.png', 'equipment.parquet'):
                    shutil.copyfile(SAMPLE / name, directory / name)
                (directory / 'events.parquet').write_bytes(b'UI fixture: never used for inference')
                names = ['radar.png', 'equipment.parquet', 'events.parquet', f'round_{number}.json']
                demo_import._json(directory / 'import_manifest.json', {
                    'complete': True, 'map': 'de_mirage', 'sha256': digest,
                    'files_sha256': {name: demo_import.file_sha256(directory / name) for name in names}})
                demo_import._json(directory / 'index.json', {
                    'map': 'de_mirage', 'source_demo': 'same_name.dem', 'source_sha256': digest,
                    'import_schema_version': 1, 'default_round': number,
                    'rounds': [{'round': number, 'file': f'round_{number}.json'}]})
                jobs.append({'job_id': digest, 'state': 'complete', 'source_name': 'same_name.dem',
                             'output_dir': str(directory), 'created_at': demo_import._now()})
            with patch('models_100_replay.available_models100', return_value={}), \
                 patch('demo_import_view.list_jobs', return_value=jobs), \
                 patch.object(equipment_replay, 'predict_equipment_match', side_effect=fake_prediction):
                app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=30).run()
                self.assertFalse(app.exception)
                labels = app.selectbox(key='replay_match_choice').options
                self.assertEqual(len(labels), len(set(labels)))
                self.assertIn('same_name.dem · запись 1', labels)
                self.assertIn('same_name.dem · запись 2', labels)
                for expected_round, directory in ((2, first), (3, second)):
                    app.selectbox(key='replay_match_choice').set_value(str(Path(directory).resolve())).run()
                    self.assertFalse(app.exception)
                    self.assertEqual(payload(app)['round'], expected_round)
                app.get('button_group')[0].set_value('Загрузить демку').run()
                app.button(key='open_import_' + 'e' * 64).click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.selectbox(key='replay_match_choice').value, str(Path(second).resolve()))
                self.assertEqual(payload(app)['round'], 3)
                # Old label-only sessions migrate only if their label is unique.
                for old_label in ('Демонстрационный раунд · Aurora — Spirit', 'same_name.dem'):
                    resumed = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=30)
                    resumed.session_state['replay_match_choice'] = old_label
                    resumed.run()
                    self.assertFalse(resumed.exception)
                    self.assertEqual(resumed.selectbox(key='replay_match_choice').value, str(SAMPLE.resolve()))

    def test_real_calibration70_toggle_matches_unrounded_direct_mapper(self):
        original = SigmoidMapper.transform
        recorded = []
        def capture(mapper, p):
            result = original(mapper, p)
            recorded.append((np.asarray(p).copy(), result.copy()))
            return result
        with patch('models_100_replay.available_models100', return_value={}), \
             patch.object(SigmoidMapper, 'transform', capture), threadpool_limits(limits=4):
            app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=60).run()
            self.assertFalse(app.exception)
            baseline = payload(app)
            app.checkbox(key='use_lr_calibration').set_value(True).run()
            self.assertFalse(app.exception)
            calibrated = payload(app)
            self.assertEqual(len(recorded), 1)
            raw, direct = recorded[0]
            self.assertTrue(np.any(np.abs(raw - raw.round(4)) > 1e-8))
            active = [f['ct_probability'] for f in calibrated['frames'] if f['time'] < calibrated['outcome_time']]
            np.testing.assert_array_equal(active, direct.round(4))
            baseline_active = [f['ct_probability'] for f in baseline['frames'] if f['time'] < baseline['outcome_time']]
            np.testing.assert_array_equal(baseline_active, raw.round(4))
            self.assertTrue(calibrated['model_metrics']['calibrated'])
            app.checkbox(key='use_lr_calibration').set_value(False).run()
            self.assertFalse(app.exception)
            self.assertEqual(payload(app)['frames'], baseline['frames'])

    def test_verified100_release_selects_all_three_families_in_real_app(self):
        fixture = fixtures.Models100Replay
        fixture.setUpClass()
        try:
            available = models_100_replay.available_models100(fixture.root)
            self.assertEqual(set(available), set(models_100_replay.MODEL_KEYS))
            # app.py stats weights under its root; absolute fixture paths only
            # adapt that UI cache fingerprint. Actual adapter verifies its registry.
            choices = copy.deepcopy(available)
            for item in choices.values():
                item['artifacts'] = [str(fixture.root / p) for p in item['artifacts']]
            predict = models_100_replay.predict100
            metadata = equipment_replay.equipment_source_metadata
            def source_meta(root, source_demo, source_sha256=None, stage=50):
                return metadata(fixture.root if stage == 100 else root, source_demo, source_sha256, stage)
            def infer(root, index, replays, key, replay_dir=None, calibrated=False):
                return predict(fixture.root, index, replays, key, fixture.sample, calibrated)
            with patch.object(models_100_replay, 'available_models100', return_value=choices), \
                 patch.object(models_100_replay, 'predict100', side_effect=infer), \
                 patch.object(equipment_replay, 'equipment_source_metadata', side_effect=source_meta), \
                 threadpool_limits(limits=4):
                app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=60).run()
                self.assertFalse(app.exception)
                selector = app.selectbox(key='defense_replay_model')
                self.assertEqual(len(selector.options), 3)
                self.assertTrue(all(option.count('100 демо') == 1 for option in selector.options))
                for key in models_100_replay.MODEL_KEYS:
                    label = next(label for label in selector.options if label.startswith(choices[key]['label']))
                    app.selectbox(key='defense_replay_model').set_value(label).run()
                    self.assertFalse(app.exception)
                    current = payload(app)
                    self.assertEqual(current['model_release']['key'], key)
                    self.assertEqual(current['model_metrics']['train_matches'], 76)
                    self.assertEqual(current['model_metrics']['test_cohort'], 'control9')
                    self.assertEqual(current['round'], 2)
        finally:
            fixture.tearDownClass()

    def test_readiness_only_requires100_when_completion_is_claimed(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'report_work', prefix='readiness100_') as temporary:
            root = Path(temporary)
            release = root / 'data/position_dataset_100/models'
            release.mkdir(parents=True)
            (release / 'protocol.json').write_text('{}', encoding='utf-8')
            with patch.object(models_100_replay, 'load_registry100', side_effect=AssertionError('Partial collection is optional')):
                self.assertEqual(check_defense.check_release100(root), [])
            for marker in ('evaluation/complete.json', 'verification.json'):
                path = release / marker
                path.parent.mkdir(exist_ok=True)
                path.write_text('{}', encoding='utf-8')
                with patch.object(models_100_replay, 'load_registry100', side_effect=ValueError('invalid release')):
                    self.assertIn('invalid release', check_defense.check_release100(root)[0])
                with patch.object(models_100_replay, 'load_registry100', return_value={}) as validate:
                    self.assertEqual(check_defense.check_release100(root), [])
                    validate.assert_called_once_with(root)
                path.unlink()


if __name__ == '__main__':
    unittest.main()
