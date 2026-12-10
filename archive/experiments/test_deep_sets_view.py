"""Acceptance checks for comparable metrics and preserved analysis navigation."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from streamlit.testing.v1 import AppTest

from compact_analysis_view import ABLATION_PATH, MODEL_DEFINITIONS
from deep_sets_view import (EXPERIMENT_PATH, ORDER, PHASES, ROUTE, SECTIONS,
                            comparison_rows, phase_rows, read_deep_sets_report)
from hgb_learning_height_view import EXPERIMENT_PATH as HEIGHT_PATH
from hgb_regularization_view import REGULARIZATION_PATH
from record_experiment_history import run_identity
from test_hgb_learning_height_view import fixture as height_fixture
from test_hgb_regularization_view import fixture as regularization_fixture
from test_interaction_analysis import fixture as ablation_fixture, score, write_json


def fixture():
    result = {'schema_version': 1, 'experiment': 'deep_sets', 'variant_order': ORDER.copy(),
        'selected_variant': 'lr', 'variants': {key: {'label': label, 'model_file': 'unused', 'metrics_file': 'unused'}
            for key, label in zip(ORDER, ['HGB · исходный', 'LR · подбор', 'Deep Sets'])},
        'counts': {'dataset_demos': 70, 'train_demos': 56, 'train_states': 22808,
                   'test_demos': 9, 'test_states': 3948, 'holdout_demos': 5, 'holdout_states': 2334},
        'train_models': dict(zip(ORDER, [score(.83), score(.78), score(.82)])),
        'oof_models': dict(zip(ORDER, [score(.74), score(.76), score(.75)])),
        'monitoring9_models': dict(zip(ORDER, [score(.73), score(.74), score(.81)])),
        'models': dict(zip(ORDER, [score(.72), score(.73), score(.79)])),
        'threshold': .5, 'parameter_search': False, 'monitoring_used_for_selection': False,
        'fresh_holdout': False, 'all_original_states_kept': True, 'baseline_predictions_reused': True,
        'config': {'player_widths': [32, 32], 'dropout': .1}, 'phase_metrics': {}}
    for section, count in SECTIONS.items():
        counts = [int(count * .46), int(count * .40)]
        counts.append(count - sum(counts))
        result['phase_metrics'][section] = {key: {phase: {'states': size,
            'accuracy': result[section][key]['accuracy'], 'brier': result[section][key]['brier']}
            for phase, size in zip(PHASES, counts)} for key in ORDER}
    return result


class DeepSetsUI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cs2-deep-sets-ui-')
        self.root = Path(self.temp.name)
        self.path = self.root / EXPERIMENT_PATH / 'comparison.json'
        write_json(self.root / ABLATION_PATH / 'comparison.json', ablation_fixture())
        write_json(self.root / REGULARIZATION_PATH / 'comparison.json', regularization_fixture())
        write_json(self.root / HEIGHT_PATH / 'comparison.json', height_fixture())
        old = {'monitoring9_models': {key: score(.7) for key, *_ in MODEL_DEFINITIONS},
               'models': {key: score(.69) for key, *_ in MODEL_DEFINITIONS},
               'monitoring_used_for_selection': False, 'baseline_predictions_reused': True,
               'monitoring9_demos': 9, 'monitoring9_states': 3948,
               'monitoring_demos': 5, 'monitoring_states': 2334}
        write_json(self.root / 'data/position_dataset_70/tactical/hgb/monitoring_evaluation.json', old)

    def tearDown(self):
        self.temp.cleanup()

    def app(self):
        return AppTest.from_string('from compact_analysis_view import render_compact_analysis\n'
                                  f'render_compact_analysis({str(self.root)!r})\n', default_timeout=20).run()

    def test_comparable_scores_controls_and_oof_selection(self):
        report = fixture()
        write_json(self.path, report)
        app = self.app()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key='compact_comparison').value, ROUTE)
        self.assertEqual(app.selectbox(key='deep_sets_detail').value, 'lr')
        frame = app.dataframe[0].value
        self.assertEqual(frame['На обучении, %'].round().tolist(), [83., 78., 82.])
        self.assertEqual(frame['OOF, %'].round().tolist(), [74., 76., 75.])
        self.assertEqual(frame['Контроль, %'].round().tolist(), [73., 74., 81.])
        self.assertTrue(any('не новый независимый тест' in item.value for item in app.caption))
        self.assertTrue(any('−1.00' in item.value or '-1.00' in item.value for item in app.caption))
        app.radio(key='deep_sets_control').set_value('5 дополнительных контрольных матчей').run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[0].value['Контроль, %'].round().tolist(), [72., 73., 79.])
        self.assertEqual(app.selectbox(key='deep_sets_detail').value, 'lr')
        app.selectbox(key='deep_sets_detail').set_value('deep_sets').run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[2].value.to_numpy().tolist(), report['models']['deep_sets']['confusion_matrix'])

    def test_phase_population_is_complete_and_separate_from_selected_control(self):
        report = fixture()
        write_json(self.path, report)
        app = self.app()
        for option, section in [('OOF · обучающие матчи', 'oof_models'),
                                ('9 контрольных матчей', 'monitoring9_models'),
                                ('5 дополнительных контрольных матчей', 'models')]:
            app.radio(key='deep_sets_phase_control').set_value(option).run()
            self.assertFalse(app.exception)
            frame = app.dataframe[1].value
            self.assertEqual(frame['Состояний'].sum(), SECTIONS[section])
            self.assertAlmostEqual(frame['Доля, %'].sum(), 100.)
            self.assertEqual(frame['Deep Sets'].round().tolist(), [round(report[section]['deep_sets']['accuracy'] * 100)] * 3)
        self.assertTrue(any('не обязательно' in item.value for item in app.caption))
        self.assertTrue(any('не заменяет общую' in item.value for item in app.caption))

    def test_old_routes_archive_and_download_remain_available(self):
        write_json(self.path, fixture())
        (self.path.parent / 'comparison.png').write_bytes(b'fixture PNG download')
        app = self.app()
        self.assertFalse(app.exception)
        downloads = app.get('download_button')
        self.assertEqual(len(downloads), 1)
        self.assertEqual(downloads[0].label, 'Скачать сравнение Deep Sets (PNG)')
        for option, count in [('Объём данных и высота', 2), ('Регуляризация HGB', 2),
                              ('Взаимодействия и движение', 3), ('Все модели', 7), (ROUTE, 3)]:
            app.radio(key='compact_comparison').set_value(option).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe[0].value), count)
        self.assertTrue(any(item.label == 'Архив экспериментов и полная история' for item in app.expander))

    def test_invalid_or_partial_comparison_keeps_previous_default(self):
        self.assertIsNone(read_deep_sets_report(self.root))
        invalids = []
        for key, value in [('parameter_search', True), ('monitoring_used_for_selection', True),
                           ('fresh_holdout', True), ('all_original_states_kept', False),
                           ('baseline_predictions_reused', False), ('threshold', .6), ('selected_variant', 'missing'),
                           ('variant_order', ['lr', 'hgb', 'deep_sets']), ('variants', None),
                           ('phase_metrics', None), ('train_models', None)]:
            report = fixture(); report[key] = value; invalids.append(report)
        report = fixture(); report['counts']['test_states'] -= 1; invalids.append(report)
        report = fixture(); report['oof_models']['deep_sets']['accuracy'] = float('nan'); invalids.append(report)
        report = fixture(); del report['models']['hgb']; invalids.append(report)
        report = fixture(); report['phase_metrics']['models']['deep_sets']['postplant']['states'] -= 1; invalids.append(report)
        report = fixture(); report['phase_metrics']['models']['lr']['postplant']['brier'] = 2; invalids.append(report)
        report = fixture(); del report['phase_metrics']['oof_models']['lr']['postplant']; invalids.append(report)
        report = fixture(); report['phase_metrics']['models']['lr']['postplant']['states'] -= 1
        report['phase_metrics']['models']['lr']['losses_preplant']['states'] += 1; invalids.append(report)
        for report in invalids:
            write_json(self.path, report)
            self.assertIsNone(read_deep_sets_report(self.root))
        app = self.app()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key='compact_comparison').value, 'Объём данных и высота')

    def test_history_identity_preserves_previous_runs_and_distinguishes_player_inputs(self):
        history = json.loads((Path(__file__).resolve().parent / 'experiment_history.json').read_text(encoding='utf-8'))
        self.assertTrue(all(run['id'] == run_identity(run) for run in history['runs']))
        old = {'dataset_demos': 70, 'train_demos': 56, 'test_demos': 9, 'train_states': 22808,
               'test_states': 3948, 'algorithm': 'Deep Sets', 'accuracy': .74,
               'brier': .16, 'dataset_sha256': 'fixture', 'feature_set': 'tactical'}
        self.assertNotEqual(run_identity(old), run_identity({**old, 'feature_set': 'deep_sets'}))
        self.assertEqual(run_identity(old), run_identity({key: value for key, value in old.items() if key != 'feature_set'}))

    def test_archive_names_deep_sets_and_its_inputs(self):
        history = json.loads((Path(__file__).resolve().parent / 'experiment_history.json').read_text(encoding='utf-8'))
        runs = copy.deepcopy(history['runs'])
        runs.append({**runs[-1], 'label': 'Deep Sets · пример', 'algorithm': 'Deep Sets',
                     'feature_set': 'deep_sets', 'tuning': False})
        write_json(self.root / 'experiment_history.json', {'runs': runs})
        app = AppTest.from_string('import json\nfrom pathlib import Path\n'
                                  'from dataset_progress_view import _render_history\n'
                                  f'root=Path({str(self.root)!r})\n'
                                  "_render_history(root, json.loads((root/'experiment_history.json').read_text(encoding='utf-8'))['runs'])\n",
                                  default_timeout=15).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[1].value.iloc[-1]['Алгоритм'], 'Deep Sets')
        self.assertEqual(app.dataframe[1].value.iloc[-1]['Признаки'], 'Данные каждого игрока + 136 признаков')


if __name__ == '__main__':
    unittest.main()
