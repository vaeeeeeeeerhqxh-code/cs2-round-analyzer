"""Meaningful UI checks using explicit synthetic diagnostic fixtures."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from streamlit.testing.v1 import AppTest

from hgb_diagnostics_view import DIAGNOSTICS_PATH, SECTIONS, _safe_image


def score(accuracy):
    return {'accuracy': accuracy, 'brier': .2, 'round_weighted_brier': .19}


def training():
    return {'schema_version': 1, 'models': {key: {
        'label': label, 'feature_count': count, 'final_train': score(.9), 'oof': score(.74),
        'monitoring9': score(.73), 'reused5': score(.72), 'gap_train_oof_pp': 16}
        for key, label, count in [('baseline', 'HGB136', 136), ('interactions', 'HGB180', 180),
                                  ('motion', 'HGB224', 224)]}, 'notes': ['Synthetic test fixture']}


def gates():
    def rules():
        return {'all': {'metrics': score(.73), 'coverage': 1., 'round_coverage': 1.,
                        'first_eligible': {'metrics': score(.6)}},
                'first_kill': {'metrics': score(.81), 'coverage': .65, 'round_coverage': .95,
                               'first_eligible': {'metrics': score(.7)}}}
    return {'fixed_rules': [{'id': 'all', 'label': 'Все кадры'},
                            {'id': 'first_kill', 'label': 'После первого убийства'}],
            'cohorts': {key: {'models': {'baseline': {'rules': rules()}}, 'trigger_summary': {
                'first_event': {'elapsed_seconds': {'median': .3}}}}
                for key in ['monitoring9', 'reused5', 'oof']}}


class DiagnosticsUI(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='cs2-diagnostics-ui-')
        self.root = Path(self.temporary.name)
        self.base = self.root / DIAGNOSTICS_PATH
        self.base.mkdir(parents=True)

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, name, data):
        (self.base / name).write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')

    def app(self):
        return AppTest.from_string('from hgb_diagnostics_view import render_hgb_diagnostics\n'
                                  f'render_hgb_diagnostics({str(self.root)!r})', default_timeout=15).run()

    def test_missing_partial_and_invalid_json_do_not_break_existing_analysis(self):
        app = self.app()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.expander), 0)
        (self.base / 'train_validation.json').write_text('{', encoding='utf8')
        app = self.app()
        self.assertFalse(app.exception)
        self.assertTrue(app.info)
        app.radio(key='hgb_diagnostic_section').set_value(SECTIONS[1]).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.info)

    def test_training_is_distinguished_from_oof_and_control(self):
        self.write('train_validation.json', training())
        app = self.app()
        self.assertFalse(app.exception)
        frame = app.dataframe[0].value
        self.assertEqual(frame['На обучении, %'].tolist(), [90.] * 3)
        self.assertEqual(frame['OOF, %'].tolist(), [74.] * 3)
        self.assertEqual(frame['Контроль 9, %'].tolist(), [73.] * 3)
        self.assertEqual(frame['Разрыв обучение − OOF, п.п.'].tolist(), [16.] * 3)
        self.assertTrue(any('не оценка качества на новых данных' in item.value for item in app.caption))

    def test_event_gate_retains_coverage_and_first_prediction_as_separate_measures(self):
        self.write('event_gates.json', gates())
        app = self.app()
        app.radio(key='hgb_diagnostic_section').set_value(SECTIONS[2]).run()
        self.assertFalse(app.exception)
        for cohort in ['9 контрольных матчей', '5 контрольных матчей', 'OOF · обучающие матчи']:
            app.radio(key='hgb_gate_cohort').set_value(cohort).run()
            frame = app.dataframe[0].value
            self.assertEqual(frame['Accuracy оставшихся кадров, %'].round(3).tolist(), [73., 81.])
            self.assertEqual(frame['Охват кадров, %'].tolist(), [100., 65.])
            self.assertEqual(frame['Первый прогноз раунда, %'].tolist(), [60., 70.])
        self.assertTrue(any('общая точность не изменилась' in item.value for item in app.info))
        self.assertTrue(any('0.30 с' in item.value for item in app.caption))

    def test_case_map_observations_and_hypotheses_stay_separate(self):
        (self.base / 'maps').mkdir()
        source = Path(__file__).resolve().parent / 'data/sample_replay/radar.png'
        target = self.base / 'maps/case_01.png'
        shutil.copyfile(source, target)
        self.write('error_cases.json', {'selection_warning': 'Специально отобранная ошибка, не случайная выборка.',
            'cases': [{'case_id': 'case_01', 'title': 'Synthetic case', 'demo_filename': 'test.dem',
                       'round': 3, 'elapsed': 45., 'predicted_confidence': .95, 'predicted_side': 'CT',
                       'actual_winner': 'T', 'map_file': str(target.relative_to(self.root)),
                       'observed_facts': ['Наблюдаемый факт'], 'hypotheses': ['Проверяемая гипотеза'],
                       'limitations': ['Нет данных о видимости']} ]})
        app = self.app()
        app.radio(key='hgb_diagnostic_section').set_value(SECTIONS[1]).run()
        self.assertFalse(app.exception)
        self.assertEqual([item.value for item in app.metric], ['CT · 95.0%', 'T', '45.0 с'])
        self.assertTrue(any('Что подтверждается данными' in item.value for item in app.markdown))
        self.assertTrue(any('не доказывают причину' in item.value for item in app.caption))
        self.assertEqual(_safe_image(self.root, str(target.relative_to(self.root))), target.resolve())
        self.assertIsNone(_safe_image(self.root, '../outside.png'))
        self.assertIsNone(_safe_image(self.root, str(source)))


if __name__ == '__main__':
    unittest.main()
