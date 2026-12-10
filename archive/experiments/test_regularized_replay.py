"""Replay acceptance checks; no fitting, source edits or regenerated sidecars."""

import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import equipment_replay as replay_api
from tactical_features import TACTICAL_FEATURES


ROOT = Path(__file__).resolve().parent
KEY = replay_api.HGB_REGULARIZED_70
MODEL = replay_api.equipment_model_path(ROOT, KEY)
SAMPLE = ROOT / 'data/sample_replay'


class RegularizedRegistry(unittest.TestCase):
    def test_new_key_is_separate_native_tactical_model(self):
        self.assertIn(KEY, replay_api.TACTICAL_KEYS)
        self.assertIn(KEY, replay_api.EQUIPMENT_KEYS)
        self.assertEqual(replay_api.equipment_stage(KEY), 70)
        self.assertEqual(replay_api.equipment_kind(KEY), replay_api.EQUIPMENT_POSITION)
        self.assertEqual(MODEL, ROOT / 'data/position_dataset_70/tactical/hgb_regularized/position_model.joblib')
        self.assertEqual(replay_api.equipment_model_path(ROOT, replay_api.HGB_POSITION_70),
                         ROOT / 'data/position_dataset_70/tactical/hgb/position_model.joblib')


@unittest.skipUnless(replay_api.equipment_model_ready(ROOT, KEY), 'Frozen regularized model/report not ready')
class RegularizedReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(MODEL)
        cls.report = json.loads((MODEL.parent / 'position_model_metrics.json').read_text(encoding='utf-8'))
        cls.index = json.loads((SAMPLE / 'index.json').read_text(encoding='utf-8'))
        cls.source = {item['round']: json.loads((SAMPLE / item['file']).read_text(encoding='utf-8'))
                      for item in cls.index['rounds']}
        cls.meta, cls.requests = replay_api.replay_requests(ROOT, cls.index, cls.source, 70)
        # A saved, verified sidecar must exist; the tests cannot silently parse a demo.
        manifest = json.loads((SAMPLE / 'equipment_manifest.json').read_text(encoding='utf-8'))
        if manifest['equipment_sha256'] != replay_api._sha(SAMPLE / 'equipment.parquet'):
            raise AssertionError('Saved sample sidecar differs')
        cls.table = pd.read_parquet(SAMPLE / 'equipment.parquet')
        cls.protected = {p: replay_api._sha(p) for p in [MODEL,
            MODEL.parent / 'position_model_metrics.json', SAMPLE / 'equipment.parquet',
            SAMPLE / 'equipment_manifest.json', ROOT / 'mirage_zones.json']}

    @classmethod
    def tearDownClass(cls):
        for path, expected in cls.protected.items():
            if replay_api._sha(path) != expected:
                raise AssertionError(f'Test changed source artifact: {path}')

    def predict(self, *, bundle=None, future=False, source=None, requests=None, table=None):
        chosen = self.bundle if bundle is None else bundle
        source = self.source if source is None else source
        requests = self.requests if requests is None else requests
        table = self.table if table is None else table
        original_predict = chosen['model'].predict_proba
        captured = []

        def capture(frame):
            captured.append(frame.copy())
            return original_predict(frame)

        read_parquet = pd.read_parquet

        def read_events(path, *args, **kwargs):
            frame = read_parquet(path, *args, **kwargs)
            if future and Path(path).name == 'events.parquet':
                extra = frame.loc[frame.event_type.eq('BOMB_PLANT')].iloc[[0]].copy()
                extra['round'] = int(requests.iloc[0]['round'])
                extra['tick'] = int(requests.tick.max()) + 100000
                frame = pd.concat([frame, extra], ignore_index=True)
            return frame

        # Keep sidecar use read-only while exercising the real feature construction,
        # event filtering, native model inference and replay result assembly.
        with patch.object(replay_api, 'equipment_sidecar', return_value=(self.meta, requests, table)), \
             patch.object(replay_api.joblib, 'load', return_value=chosen), \
             patch.object(replay_api.pd, 'read_parquet', side_effect=read_events), \
             patch.object(chosen['model'], 'predict_proba', side_effect=capture), \
             threadpool_limits(limits=4):
            result = replay_api.predict_equipment_match(ROOT, self.index, copy.deepcopy(source), KEY, replay_dir=SAMPLE)
        self.assertEqual(len(captured), 1)
        return result, captured[0]

    def test_sample_predictions_match_native_saved_model(self):
        result, frame = self.predict()
        self.assertEqual(frame.columns.tolist(), TACTICAL_FEATURES)
        self.assertTrue(np.isfinite(frame.to_numpy()).all())
        expected = self.bundle['model'].predict_proba(frame)[:, list(self.bundle['model'].classes_).index(1)]
        actual = [f['ct_probability'] for replay in result.values() for f in replay['frames']
                  if f['time'] < replay.get('outcome_time', replay['duration'])]
        np.testing.assert_array_equal(actual, np.round(expected, 4))
        for replay in result.values():
            self.assertEqual(replay['model_metrics']['test_accuracy'], self.report['models']['С позициями']['accuracy'])
            self.assertEqual(replay['tuning_context']['selected_candidate'], self.bundle['selected_candidate'])
            self.assertTrue(replay['equipment_context']['exact_ticks'])
            self.assertEqual(replay['tactical_context']['events_policy'], 'tick <= current frame tick')

    def test_exact_canonical_anchor_replay_matches_dataset_features(self):
        # The portable replay and training states have different sampling phases:
        # never use nearest ticks to claim feature parity. Construct a separate
        # replay at the dataset's exact ticks using its saved ten-player frames.
        number = next(iter(self.source))
        filters = [('demo_sha256', '==', self.meta['sha256']), ('round', '==', number)]
        stored = pd.read_parquet(ROOT / 'data/position_dataset_70/tactical/position_states.parquet',
                                 filters=filters).reset_index(drop=True)
        table = pd.read_parquet(ROOT / 'data/position_dataset_70/equipment/player_equipment.parquet', filters=filters)
        requests = stored[['round', 'tick', 'elapsed']].copy()
        source = copy.deepcopy(self.source)
        source[number]['frames'] = []
        for anchor in requests.itertuples():
            players = [{**p, 'id': str(p['steamid']), 'x': round(p['x'], 1), 'y': round(p['y'], 1)}
                       for p in table.loc[table.tick.eq(anchor.tick)].to_dict('records')]
            self.assertEqual(len(players), 10)
            source[number]['frames'].append({'time': float(anchor.elapsed), 'tick': int(anchor.tick), 'players': players})
        _, frame = self.predict(source=source, requests=requests, table=table)
        self.assertEqual(len(frame), len(stored))
        self.assertGreater(len(frame), 10)
        # Historical positional aggregates use raw radar coordinates; portable
        # replay JSON rounds each coordinate to 0.1 px. The maximum normalized
        # distance error is sqrt(2) * 0.1 / 1024 < 0.00015. Tactical features
        # already share rounding, so only the seven legacy continuous values
        # receive this geometric tolerance; counts/equipment/C4 must agree.
        rounded_position = {f'{side}_{feature}' for side in ('ct', 't')
                            for feature in ('mean_x', 'mean_y', 'spread')} | {'nearest_opponents'}
        for name in TACTICAL_FEATURES:
            np.testing.assert_allclose(frame[name], stored[name], rtol=0,
                                       atol=.00015 if name in rounded_position else 1e-7,
                                       err_msg=name)

    def test_future_bomb_event_does_not_change_features_or_predictions(self):
        before, features_before = self.predict()
        after, features_after = self.predict(future=True)
        pd.testing.assert_frame_equal(features_before, features_after, check_exact=True)
        self.assertEqual(before, after)

    def test_wrong_feature_order_is_rejected(self):
        wrong = {**self.bundle, 'features': list(reversed(self.bundle['features']))}
        with self.assertRaisesRegex(replay_api.EventReplayUnavailable, 'Схема'):
            self.predict(bundle=wrong)

    def test_wrong_zone_hash_is_rejected(self):
        original_sha = replay_api._sha
        with patch.object(replay_api, '_sha', side_effect=lambda p: 'wrong' if Path(p).name == 'mirage_zones.json' else original_sha(p)):
            with self.assertRaisesRegex(replay_api.EventReplayUnavailable, 'Разметка зон'):
                self.predict()

    def test_app_keeps_archived_models_and_can_select_regularized_replay(self):
        from streamlit.testing.v1 import AppTest
        with patch('models_100_replay.available_models100', return_value={}), threadpool_limits(limits=4):
            app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=60).run()
            self.assertFalse(app.exception)
            model_choice = next(item for item in app.selectbox if item.label == 'Прогноз раунда')
            self.assertEqual(model_choice.value, 'Логистическая регрессия')
            self.assertEqual(len(model_choice.options), 3)
            app.checkbox(key='replay_archive_models').set_value(True).run()
            model_choice = next(item for item in app.selectbox if item.label == 'Прогноз раунда')
            self.assertIn('С позициями · 50 демо', model_choice.options)
            self.assertIn('HGB · регуляризация · 70 демо', model_choice.options)
            match = next(item for item in app.selectbox if item.label == 'Матч для повтора')
            match.set_value('Демонстрационный раунд · Aurora — Spirit').run()
            self.assertFalse(app.exception)
            next(item for item in app.selectbox if item.label == 'Прогноз раунда').set_value('HGB · регуляризация · 70 демо').run()
            self.assertFalse(app.exception)
            self.assertTrue(any('Регуляризация ограничивает' in item.value for item in app.caption))
            self.assertTrue(any('Выбранные гиперпараметры' in item.label for item in app.expander))


if __name__ == '__main__':
    unittest.main()
