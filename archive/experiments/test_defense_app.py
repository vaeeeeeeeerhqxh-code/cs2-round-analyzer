"""Acceptance of the three-model defense surface and exact saved-model replay."""

import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from threadpoolctl import threadpool_limits

import equipment_replay as replay_api
from defense_view import DEFENSE_MODELS, ORDER, REPLAY_LABELS, comparison_rows, read_defense_results
from state_mlp import StateMLPPredictor

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / 'data/sample_replay'


def replay_from_app(app):
    html = app.get('iframe')[0].proto.srcdoc
    start = html.index('const replay=') + len('const replay=')
    return json.JSONDecoder().raw_decode(html[start:])[0]


class DefenseResults(unittest.TestCase):
    def test_three_exact_configurations_and_metrics(self):
        report = read_defense_results(ROOT)
        self.assertEqual(ORDER, ['lr', 'hgb', 'mlp'])
        self.assertEqual(list(REPLAY_LABELS.values()), [replay_api.TUNED_POSITION_70,
                         replay_api.HGB_REGULARIZED_70, replay_api.TUNED_MLP_70])
        table = comparison_rows(report)
        self.assertEqual(len(table), 3)
        np.testing.assert_allclose(table['OOF, %'], [75.4954401964223, 74.48702209750965, 75.46913363732024], atol=1e-12)
        for section in ['oof_models', 'monitoring9_models', 'models']:
            for key in ORDER:
                score = report[section][key]
                self.assertEqual(np.asarray(score['confusion_matrix']).sum(),
                                 {'oof_models': 22808, 'monitoring9_models': 3948, 'models': 2334}[section])

    def test_single_pausing_swing_handler_and_full_time_range(self):
        html = (ROOT / 'replay_ui.html').read_text(encoding='utf-8')
        self.assertEqual(html.count("$('impactCard').onclick="), 1)
        self.assertIn("if(impact){playing=false;", html)
        self.assertIn("t=impact.after_time??impact.time", html)
        self.assertIn("$('seek').max=duration", html)
        self.assertIn('const outcomeTime=replay.outcome_time??duration', html)


class DefenseReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = json.loads((SAMPLE / 'index.json').read_text(encoding='utf-8'))
        cls.source = {item['round']: json.loads((SAMPLE / item['file']).read_text(encoding='utf-8'))
                      for item in cls.index['rounds']}
        cls.meta, cls.requests = replay_api.replay_requests(ROOT, cls.index, cls.source, 70)
        cls.table = pd.read_parquet(SAMPLE / 'equipment.parquet')
        cls.protected = {path: replay_api._sha(path) for path in [SAMPLE / 'equipment.parquet',
            SAMPLE / 'equipment_manifest.json', ROOT / 'mirage_zones.json',
            *(replay_api.equipment_model_path(ROOT, item['replay_key']) for item in DEFENSE_MODELS)]}

    @classmethod
    def tearDownClass(cls):
        for path, expected in cls.protected.items():
            if replay_api._sha(path) != expected:
                raise AssertionError('Source artifact changed: ' + str(path))

    def check_result(self, result, expected):
        actual = []
        for number, replay in result.items():
            active = [frame for frame in replay['frames'] if frame['time'] < replay['outcome_time']]
            terminal = [frame for frame in replay['frames'] if frame['time'] >= replay['outcome_time']]
            actual.extend(frame['ct_probability'] for frame in active)
            self.assertGreater(replay['duration'], 90)
            self.assertEqual(replay['duration'], self.source[number]['duration'])
            self.assertGreaterEqual(replay['frames'][-1]['time'], replay['outcome_time'])
            self.assertTrue(terminal)
            self.assertTrue(all(frame['ct_probability'] == active[-1]['ct_probability'] for frame in terminal))
            self.assertEqual(replay['summary']['initial_ct_probability'], active[0]['ct_probability'])
            largest = replay['summary']['biggest_event']
            self.assertIsNotNone(largest)
            self.assertLess(largest['after_time'], replay['outcome_time'])
            self.assertEqual(abs(largest['delta_pp']), max(abs(event['delta_pp']) for event in replay['events'] if 'delta_pp' in event))
        np.testing.assert_allclose(actual, [round(float(v), 4) for v in expected], atol=1e-4, rtol=0)

    def test_all_three_replays_match_saved_models_and_reach_outcome(self):
        for item in DEFENSE_MODELS:
            key = item['replay_key']
            captured = []
            path = replay_api.equipment_model_path(ROOT, key)
            if key == replay_api.TUNED_MLP_70:
                predictor = StateMLPPredictor(path.parent).load()
                original = predictor.predict

                def capture(frame):
                    captured.append(frame.copy())
                    return original(frame)

                with patch.object(replay_api, 'equipment_sidecar', return_value=(self.meta, self.requests, self.table)), \
                     patch.object(predictor, 'predict', side_effect=capture), threadpool_limits(limits=4):
                    result = replay_api.predict_equipment_match(ROOT, self.index, copy.deepcopy(self.source), key,
                                                               replay_dir=SAMPLE, predictor=predictor)
                self.assertEqual(len(captured), 1)
                values = captured[0][predictor.features].to_numpy(np.float32)
                direct = np.asarray(predictor.model((values - predictor.mean) / predictor.scale, training=False))[:, 0]
            else:
                bundle = joblib.load(path)
                original = bundle['model'].predict_proba

                def capture(frame):
                    captured.append(frame.copy())
                    return original(frame)

                with patch.object(replay_api, 'equipment_sidecar', return_value=(self.meta, self.requests, self.table)), \
                     patch.object(replay_api.joblib, 'load', return_value=bundle), \
                     patch.object(bundle['model'], 'predict_proba', side_effect=capture), threadpool_limits(limits=4):
                    result = replay_api.predict_equipment_match(ROOT, self.index, copy.deepcopy(self.source), key, replay_dir=SAMPLE)
                self.assertEqual(len(captured), 1)
                direct = bundle['model'].predict_proba(captured[0])[:, list(bundle['model'].classes_).index(1)]
            self.check_result(result, direct)


class DefenseApp(unittest.TestCase):
    def setUp(self):
        legacy_release = patch('models_100_replay.available_models100', return_value={})
        legacy_release.start()
        self.addCleanup(legacy_release.stop)

    def make_app(self):
        return AppTest.from_file(str(ROOT / 'app.py'), default_timeout=90).run()

    def test_main_three_default_sample_and_archive_models(self):
        with threadpool_limits(limits=4):
            app = self.make_app()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key='defense_replay_model').options, list(REPLAY_LABELS))
            self.assertEqual(app.selectbox(key='defense_replay_model').value, 'Логистическая регрессия')
            self.assertEqual(next(item.value for item in app.selectbox if item.label == 'Матч для повтора'),
                             'Демонстрационный раунд · Aurora — Spirit')
            for label in REPLAY_LABELS:
                app.selectbox(key='defense_replay_model').set_value(label).run()
                self.assertFalse(app.exception)
                replay = replay_from_app(app)
                self.assertEqual(replay['round'], 2)
                self.assertGreater(replay['duration'], 90)
                self.assertEqual(replay['frames'][-1]['ct_probability'], replay['frames'][-2]['ct_probability'])
            app.checkbox(key='replay_archive_models').set_value(True).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.selectbox(key='defense_replay_model').options), 20)
            self.assertIn('С позициями · 50 демо', app.selectbox(key='defense_replay_model').options)
            app.checkbox(key='replay_archive_models').set_value(False).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key='defense_replay_model').options, list(REPLAY_LABELS))

    def test_results_both_controls_all_details_archive_and_about(self):
        with threadpool_limits(limits=4):
            app = self.make_app()
            app.get('button_group')[0].set_value('Анализ модели').run()
            self.assertFalse(app.exception)
            expected = read_defense_results(ROOT)
            pd.testing.assert_frame_equal(app.dataframe[0].value, comparison_rows(expected))
            self.assertFalse(any(item.key == 'compact_comparison' for item in app.radio))
            for name, section in [('OOF: пять разбиений', 'oof_models'),
                                   ('9 контрольных демо', 'monitoring9_models'), ('5 контрольных демо', 'models')]:
                app.radio(key='defense_control').set_value(name).run()
                for key in ORDER:
                    app.selectbox(key='defense_detail_model').set_value(key).run()
                    self.assertFalse(app.exception)
                    self.assertEqual(app.dataframe[1].value.to_numpy().tolist(), expected[section][key]['confusion_matrix'])
            app.checkbox(key='defense_archive').set_value(True).run()
            self.assertFalse(app.exception)
            self.assertIn('Deep Sets · данные игроков', app.radio(key='compact_comparison').options)
            app.selectbox(key='compact_archive').set_value('Полная история экспериментов').run()
            self.assertFalse(app.exception)
            release = json.loads((ROOT / 'defense_release.json').read_text(encoding='utf-8'))
            history = json.loads((ROOT / 'experiment_history.json').read_text(encoding='utf-8'))['runs']
            old_runs = history[:release['history_runs']]
            tables = [item.value for item in app.dataframe if {'Запуск', 'Accuracy', 'Brier'} <= set(item.value.columns)]
            self.assertEqual(len(tables), 1)
            self.assertGreaterEqual(len(tables[0]), len(old_runs))
            self.assertEqual(tables[0]['Запуск'].iloc[:len(old_runs)].tolist(), [run['label'] for run in old_runs])
            self.assertEqual(tables[0]['Accuracy'].iloc[:len(old_runs)].tolist(),
                             [f"{100 * run['accuracy']:.{run['accuracy_digits']}f}%" for run in old_runs])
            app.get('button_group')[0].set_value('О проекте').run()
            self.assertFalse(app.exception)
            self.assertTrue(any('ВТ-24-А' in item.value for item in app.caption))

    def test_missing_tensorflow_is_actionable_without_silent_model_switch(self):
        import streamlit as st
        st.cache_resource.clear()
        st.cache_data.clear()
        with patch.object(StateMLPPredictor, 'load', side_effect=ImportError('tensorflow unavailable')), threadpool_limits(limits=4):
            app = self.make_app()
            app.selectbox(key='defense_replay_model').set_value('MLP').run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key='defense_replay_model').value, 'MLP')
            self.assertTrue(any('нейросетевые библиотеки' in item.value for item in app.warning))
            app.selectbox(key='defense_replay_model').set_value('Логистическая регрессия').run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get('iframe')), 1)


if __name__ == '__main__':
    unittest.main()
