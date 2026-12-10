"""UI acceptance checks with synthetic scores: no training or real artifact edits."""

from pathlib import Path
import tempfile
import unittest

from streamlit.testing.v1 import AppTest

from compact_analysis_view import MODEL_DEFINITIONS, ABLATION_PATH
from hgb_regularization_view import REGULARIZATION_PATH, read_regularization_report
from test_interaction_analysis import fixture as ablation_fixture, score, write_json


def fixture(selected='baseline'):
    old_oof, new_oof = (.75, .74) if selected == 'baseline' else (.74, .75)
    return {'schema_version': 1, 'experiment': 'hgb_regularization',
            'variant_order': ['baseline', 'regularized'], 'selected_variant': selected,
            'selected_candidate': 'baseline' if selected == 'baseline' else 'reg_leaf3_iter50',
            'best_new_candidate': 'reg_leaf3_iter50',
            'selection_policy': 'pooled training OOF accuracy@0.5; then round_weighted_brier; then fixed order',
            'variants': {
                'baseline': {'label': 'Прежний HGB', 'feature_count': 136, 'parameters': {'max_leaf_nodes': 7, 'max_iter': 200}},
                'regularized': {'label': 'HGB с регуляризацией', 'feature_count': 136, 'parameters': {'max_leaf_nodes': 3, 'max_iter': 50}}},
            'counts': {'dataset_demos': 70, 'train_demos': 56, 'train_states': 22808,
                       'test_demos': 9, 'test_states': 3948, 'holdout_demos': 5, 'holdout_states': 2334},
            'train_models': {'baseline': score(.85), 'regularized': score(.78)},
            'oof_models': {'baseline': score(old_oof), 'regularized': score(new_oof)},
            'monitoring9_models': {'baseline': score(.73), 'regularized': score(.81)},
            'models': {'baseline': score(.72), 'regularized': score(.80)},
            'monitoring_used_for_selection': False, 'fresh_holdout': False,
            'baseline_predictions_reused': True, 'threshold': .5, 'features_unchanged': True}


class RegularizationUI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cs2-regularization-ui-')
        self.root = Path(self.temp.name)
        self.path = self.root / REGULARIZATION_PATH / 'comparison.json'
        write_json(self.root / ABLATION_PATH / 'comparison.json', ablation_fixture())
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

    def test_baseline_can_remain_selected_despite_smaller_new_gap_and_better_monitor(self):
        write_json(self.path, fixture('baseline'))
        app = self.app()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key='compact_comparison').value, 'Регуляризация HGB')
        self.assertEqual(app.selectbox(key='regularization_detail').value, 'baseline')
        frame = app.dataframe[0].value
        self.assertEqual(frame['На обучении, %'].round().tolist(), [85., 78.])
        self.assertEqual(frame['OOF, %'].round().tolist(), [75., 74.])
        self.assertEqual(frame['Разрыв, п.п.'].round().tolist(), [10., 4.])
        self.assertEqual(frame['Контроль, %'].round().tolist(), [73., 81.])
        self.assertTrue(any('разрыв' in item.value and 'меньше' in item.value for item in app.caption))
        app.radio(key='regularization_control').set_value('5 дополнительных контрольных матчей').run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[0].value['Контроль, %'].round().tolist(), [72., 80.])
        self.assertEqual(app.selectbox(key='regularization_detail').value, 'baseline')

    def test_new_oof_winner_and_previous_comparisons_available(self):
        report = fixture('regularized')
        report['monitoring9_models']['regularized'] = score(.72)
        report['models']['regularized'] = score(.71)
        write_json(self.path, report)
        app = self.app()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key='regularization_detail').value, 'regularized')
        self.assertTrue(any('accuracy не выросла' in item.value for item in app.info))
        app.radio(key='compact_comparison').set_value('Взаимодействия и движение').run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 3)
        app.radio(key='compact_comparison').set_value('Все модели').run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 7)
        app.radio(key='compact_comparison').set_value('Регуляризация HGB').run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 2)

    def test_missing_and_invalid_artifacts_keep_ablation_view(self):
        self.assertIsNone(read_regularization_report(self.root))
        invalids = []
        for field, value in [('features_unchanged', False), ('monitoring_used_for_selection', True),
                             ('fresh_holdout', True), ('threshold', .6), ('selected_variant', 'missing'),
                             ('schema_version', 2), ('variants', None), ('models', None), ('counts', None)]:
            report = fixture()
            report[field] = value
            invalids.append(report)
        report = fixture()
        report['train_models']['regularized']['accuracy'] = float('nan')
        invalids.append(report)
        report = fixture()
        report['counts']['test_states'] = 1000
        invalids.append(report)
        report = fixture()
        report['variants']['regularized']['feature_count'] = 180
        invalids.append(report)
        report = fixture()
        del report['models']['regularized']
        invalids.append(report)
        for report in invalids:
            write_json(self.path, report)
            self.assertIsNone(read_regularization_report(self.root))
        app = self.app()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key='compact_comparison').value, 'Взаимодействия и движение')
        self.assertEqual(len(app.dataframe[0].value), 3)


if __name__ == '__main__':
    unittest.main()
