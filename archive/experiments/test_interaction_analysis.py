"""UI contract checks with deliberately synthetic scores; no model training."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from streamlit.testing.v1 import AppTest

from compact_analysis_view import (ABLATION_ORDER, ABLATION_PATH, CONTROL_FIVE,
                                   MODEL_DEFINITIONS, TRAIN_OOF, _ablation_results)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def score(accuracy):
    return {"accuracy": accuracy, "brier": .2, "round_weighted_brier": .19,
            "algorithm": "HistGradientBoosting", "confusion_matrix": [[3, 1], [1, 5]],
            "classification_report": {"CT": {"precision": .8, "recall": .8, "f1-score": .8, "support": 6}}}


def fixture():
    return {"schema_version": 1, "experiment": "hgb_player_ablation", "variant_order": ABLATION_ORDER,
            "variants": {key: {"label": label, "feature_count": features,
                                "model_file": "unused.joblib", "metrics_file": "unused.json"}
                         for key, label, features in [("baseline", "HGB · исходные", 136),
                                                      ("interactions", "HGB · взаимодействия", 176),
                                                      ("motion", "HGB · движение", 208)]},
            "selected_variant": "interactions", "parameters": {"max_iter": 200, "early_stopping": False},
            "counts": {"dataset_demos": 70, "train_demos": 56, "train_states": 22808,
                       "test_demos": 9, "test_states": 3948, "holdout_demos": 5, "holdout_states": 2334},
            "oof_models": {key: score(value) for key, value in zip(ABLATION_ORDER, [.70, .75, .73])},
            "monitoring9_models": {key: score(value) for key, value in zip(ABLATION_ORDER, [.71, .72, .74])},
            "models": {key: score(value) for key, value in zip(ABLATION_ORDER, [.68, .69, .71])},
            "fresh_holdout": False, "monitoring_used_for_selection": False,
            "baseline_predictions_reused": True, "threshold": .5}


class ComparisonUI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cs2-ablation-ui-")
        self.root = Path(self.temp.name)
        self.path = self.root / ABLATION_PATH / "comparison.json"
        old = {"monitoring9_models": {key: score(.7) for key, *_ in MODEL_DEFINITIONS},
               "models": {key: score(.69) for key, *_ in MODEL_DEFINITIONS},
               "monitoring_used_for_selection": False, "baseline_predictions_reused": True,
               "monitoring9_demos": 9, "monitoring9_states": 3948,
               "monitoring_demos": 5, "monitoring_states": 2334}
        write_json(self.root / "data/position_dataset_70/tactical/hgb/monitoring_evaluation.json", old)

    def tearDown(self):
        self.temp.cleanup()

    def app(self):
        source = ("from compact_analysis_view import render_compact_analysis\n"
                  f"render_compact_analysis({str(self.root)!r})\n")
        return AppTest.from_string(source, default_timeout=15).run()

    def test_existing_models_work_without_new_artifacts(self):
        app = self.app()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 7)
        self.assertFalse(any(item.key == "compact_comparison" for item in app.radio))

    def test_three_versions_all_splits_and_old_models_remain_available(self):
        write_json(self.path, fixture())
        app = self.app()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="compact_comparison").value, "Взаимодействия и движение")
        self.assertEqual(app.metric[2].value, "136 → 176 → 208")
        self.assertEqual(app.dataframe[0].value["Accuracy, %"].round().tolist(), [71., 72., 74.])
        # Monitoring winner is motion, but the train-selected interaction model stays selected.
        self.assertEqual(app.selectbox(key="ablation_detail_model").value, "HGB · взаимодействия")
        app.radio(key="ablation_control").set_value(CONTROL_FIVE).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[0].value["Accuracy, %"].round().tolist(), [68., 69., 71.])
        app.radio(key="ablation_control").set_value(TRAIN_OOF).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[0].value["Accuracy, %"].round().tolist(), [70., 75., 73.])
        self.assertTrue(any("не независимый итоговый тест" in item.value for item in app.caption))
        app.selectbox(key="ablation_chart_metric").set_value("Brier ↓").run()
        self.assertFalse(app.exception)
        app.radio(key="compact_comparison").set_value("Все модели").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 7)
        app.radio(key="compact_control").set_value(CONTROL_FIVE).run()
        self.assertFalse(app.exception)
        app.radio(key="compact_comparison").set_value("Взаимодействия и движение").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 3)

    def test_incomplete_or_invalid_experiment_is_not_displayed(self):
        valid = fixture()
        cases = []
        for field, value in [("monitoring_used_for_selection", True), ("fresh_holdout", True),
                             ("selected_variant", "missing"), ("threshold", .6)]:
            altered = copy.deepcopy(valid)
            altered[field] = value
            cases.append(altered)
        missing = copy.deepcopy(valid)
        del missing["models"]["motion"]
        cases.append(missing)
        nonfinite = copy.deepcopy(valid)
        nonfinite["models"]["motion"]["accuracy"] = float("nan")
        cases.append(nonfinite)
        wrong_counts = copy.deepcopy(valid)
        wrong_counts["counts"]["train_demos"] = 50
        cases.append(wrong_counts)
        for report in cases:
            write_json(self.path, report)
            self.assertIsNone(_ablation_results(self.root))
        app = self.app()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe[0].value), 7)


if __name__ == "__main__":
    unittest.main()
