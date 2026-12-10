"""UI checks with synthetic learning curves and an isolated height comparison."""

from pathlib import Path
import tempfile
import unittest

from streamlit.testing.v1 import AppTest

from compact_analysis_view import ABLATION_PATH, MODEL_DEFINITIONS
from hgb_learning_height_view import (EXPERIMENT_PATH, FIXED_PARAMETERS, FRACTIONS, RANGE_KIND,
                                     SUBSET_SEEDS, _curve_rows, read_learning_height_report)
from hgb_regularization_view import REGULARIZATION_PATH
from record_experiment_history import run_identity
from test_hgb_regularization_view import fixture as regularization_fixture
from test_interaction_analysis import fixture as ablation_fixture, score, write_json


def fixture():
    points = []
    for index, fraction in enumerate(FRACTIONS):
        full = fraction == 1
        point = {'fraction': fraction, 'train_demos_min': int(44 * fraction),
                 'train_demos_max': round(45 * fraction), 'train_demos_mean': 44.5 * fraction,
                 'train_states_min': int(17000 * fraction), 'train_states_max': int(19000 * fraction),
                 'repeats': 1 if full else 3, 'fold_models': 5 if full else 15,
                 'new_fits': 0 if full else 15}
        point['train_demos_mean'] = (point['train_demos_min'] + point['train_demos_max']) / 2
        for metric, mean in [('train_accuracy', .90 - index * .02),
                             ('validation_accuracy', .68 + index * .02),
                             ('oof_accuracy', .682 + index * .02),
                             ('train_brier', .10 + index * .01),
                             ('validation_brier', .20 - index * .01),
                             ('oof_brier', .21 - index * .01)]:
            point[f'{metric}_mean'] = mean
            point[f'{metric}_min'] = mean - (0 if full else .005)
            point[f'{metric}_max'] = mean + (0 if full else .005)
        point['paired_gap_mean_pp'] = 100 * (point['train_accuracy_mean'] - point['validation_accuracy_mean'])
        points.append(point)
    return {'schema_version': 1, 'experiment': 'hgb_learning_height',
            'variant_order': ['baseline', 'height'], 'selected_variant': 'baseline',
            'selection_policy': 'OOF accuracy, then round-weighted Brier, then fixed order',
            'variants': {'baseline': {'label': 'Исходный HGB', 'feature_count': 136},
                         'height': {'label': 'HGB с высотой', 'feature_count': 159}},
            'parameters': dict(FIXED_PARAMETERS),
            'counts': {'dataset_demos': 70, 'train_demos': 56, 'train_states': 22808,
                       'test_demos': 9, 'test_states': 3948, 'holdout_demos': 5, 'holdout_states': 2334},
            'train_models': {'baseline': score(.85), 'height': score(.86)},
            'oof_models': {'baseline': score(.74), 'height': score(.73)},
            'monitoring9_models': {'baseline': score(.73), 'height': score(.80)},
            'models': {'baseline': score(.72), 'height': score(.79)},
            'threshold': .5, 'parameter_search': False, 'monitoring_used_for_selection': False,
            'fresh_holdout': False, 'baseline_predictions_reused': True, 'all_original_states_kept': True,
            'history_runs': 21,
            'learning_curve': {'fractions': FRACTIONS, 'subset_seeds': SUBSET_SEEDS,
                               'full_endpoint_reused': True, 'range_kind': RANGE_KIND, 'points': points}}


class LearningHeightUI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cs2-learning-height-ui-')
        self.root = Path(self.temp.name)
        self.path = self.root / EXPERIMENT_PATH / 'comparison.json'
        write_json(self.root / ABLATION_PATH / 'comparison.json', ablation_fixture())
        write_json(self.root / REGULARIZATION_PATH / 'comparison.json', regularization_fixture())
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
                                   f'render_compact_analysis({str(self.root)!r})\n', default_timeout=15).run()

    def test_complete_report_separates_curve_means_from_full_fit_and_controls(self):
        report = fixture()
        write_json(self.path, report)
        app = self.app()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key='compact_comparison').value, 'Объём данных и высота')
        self.assertEqual(app.selectbox(key='height_detail').value, 'baseline')
        frame = app.dataframe[0].value
        self.assertEqual(frame['Признаков'].tolist(), [136, 159])
        self.assertEqual(frame['На обучении, %'].round().tolist(), [85., 86.])
        self.assertEqual(frame['OOF, %'].round().tolist(), [74., 73.])
        self.assertEqual(frame['Контроль, %'].round().tolist(), [73., 80.])
        curve = _curve_rows(report['learning_curve']['points'])
        self.assertEqual(len(curve), 8)
        self.assertEqual(curve['Доля матчей, %'].tolist(), [25., 25., 50., 50., 75., 75., 100., 100.])
        self.assertEqual(curve['Accuracy, %'].round().tolist()[-2:], [84., 74.])
        self.assertTrue(any('не доверительный интервал' in item.value for item in app.caption))
        self.assertTrue(any('это разные величины' in item.value for item in app.caption))
        self.assertTrue(any('не прогноз' in item.value for item in app.caption))
        app.radio(key='height_control').set_value('5 дополнительных контрольных матчей').run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[0].value['Контроль, %'].round().tolist(), [72., 79.])
        app.selectbox(key='height_detail').set_value('height').run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key='height_detail').value, 'height')

    def test_previous_comparisons_stay_available(self):
        write_json(self.path, fixture())
        app = self.app()
        for option, count in [('Регуляризация HGB', 2), ('Взаимодействия и движение', 3), ('Все модели', 7),
                              ('Объём данных и высота', 2)]:
            app.radio(key='compact_comparison').set_value(option).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe[0].value), count)
        self.assertTrue(any(item.label == 'Архив экспериментов и полная история' for item in app.expander))

    def test_incomplete_changed_or_mislabelled_curve_keeps_previous_default(self):
        self.assertIsNone(read_learning_height_report(self.root))
        invalids = []
        for key, value in [('parameter_search', True), ('monitoring_used_for_selection', True),
                           ('all_original_states_kept', False), ('learning_curve', None), ('variants', None),
                           ('selected_variant', 'missing')]:
            report = fixture(); report[key] = value; invalids.append(report)
        report = fixture(); report['parameters']['max_leaf_nodes'] = 5; invalids.append(report)
        report = fixture(); report['variants']['height']['feature_count'] = 158; invalids.append(report)
        report = fixture(); report['counts']['train_states'] = 22000; invalids.append(report)
        report = fixture(); report['learning_curve']['range_kind'] = '95% CI'; invalids.append(report)
        report = fixture(); report['learning_curve']['points'].pop(); invalids.append(report)
        report = fixture(); report['learning_curve']['points'][-1]['repeats'] = 3; invalids.append(report)
        report = fixture(); report['learning_curve']['points'][0]['validation_accuracy_mean'] = float('nan'); invalids.append(report)
        for report in invalids:
            write_json(self.path, report)
            self.assertIsNone(read_learning_height_report(self.root))
        app = self.app()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key='compact_comparison').value, 'Регуляризация HGB')

    def test_height_identity_does_not_collide_with_equal_old_result(self):
        run = {'dataset_demos': 70, 'train_demos': 56, 'test_demos': 9, 'train_states': 22808,
               'test_states': 3948, 'algorithm': 'HistGradientBoosting', 'accuracy': .74,
               'brier': .16, 'dataset_sha256': 'synthetic', 'feature_set': 'tactical'}
        old_id = run_identity(run)
        self.assertEqual(old_id, run_identity({key: value for key, value in run.items() if key != 'feature_set'}))
        self.assertNotEqual(old_id, run_identity({**run, 'feature_set': 'height'}))


if __name__ == '__main__':
    unittest.main()
