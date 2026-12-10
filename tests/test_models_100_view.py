"""Synthetic UI fixtures check labels/routing, never claim measured model quality."""

import copy
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from equipment_replay import EventReplayUnavailable
from models_100_view import read_models100, comparison_rows, comparison_chart_rows
from train_position_model import evaluate


def example_registry():
    labels = np.array([0] * 5 + [1] * 5)
    report = {"counts": {}, "cohorts": {}, "oof100": {}, "calibration_accepted_100": False}
    for cohort, demos in [("control9", 9), ("control5", 5), ("fresh10", 10)]:
        report["counts"][cohort] = {"states": 10, "rounds": 10, "demos": demos}
        report["cohorts"][cohort] = {}
        for i, key in enumerate(["lr70", "lr100", "hgb70", "hgb100", "mlp70", "mlp100", "lr70_calibrated", "lr100_calibrated"]):
            p = np.where(labels, .8, .2)
            p[:(i % 3)] = .9
            score = evaluate(labels, p, np.ones(10))
            score["demos"] = demos
            report["cohorts"][cohort][key] = score
            if key in ("lr100", "hgb100", "mlp100"):
                report["oof100"][key[:-3]] = copy.deepcopy(score)
    report["counts"]["train"] = {"states": 100, "rounds": 80, "demos": 76}
    return {"default_model": "hgb100", "models": {family + "100": {"family": family} for family in ("lr", "hgb", "mlp")},
            "cohorts": report["counts"], "_release": {"comparison": report}}


class Models100ViewTests(unittest.TestCase):
    def test_unfinished_release_is_not_exposed(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(EventReplayUnavailable):
                read_models100(root)

    def test_compared_columns_are_same_cohort_actual_values(self):
        report = example_registry()["_release"]["comparison"]
        rows = comparison_rows(report, "fresh10")
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(rows.iloc[0]["Accuracy 70, %"], 100.)
        self.assertAlmostEqual(rows.iloc[0]["Accuracy 100, %"], 90.)
        self.assertAlmostEqual(rows.iloc[0]["Изменение, п.п."], -10.)
        chart = comparison_chart_rows(report, "control9")
        self.assertEqual(len(chart), 6)
        self.assertEqual(set(chart["Версия"]), {"70 демо", "100 демо"})
        with self.assertRaises(ValueError):
            comparison_rows(report, "oof")

    def test_old_result_mismatches_are_rejected_too(self):
        for field, value in [("states", 11), ("accuracy", float("nan")), ("confusion_matrix", [[1, 2], [3, 5]])]:
            registry = example_registry()
            registry["_release"]["comparison"]["cohorts"]["fresh10"]["lr70"][field] = value
            with patch("models_100_view.load_registry100", return_value=registry):
                with self.assertRaises(ValueError):
                    read_models100("unused")

    def test_streamlit_defaults_to_new_control_and_preserves_negative_change(self):
        code = """
from unittest.mock import patch
from test_models_100_view import example_registry
from models_100_view import render_models100_analysis, render_models100_about
with patch('models_100_view.load_registry100', return_value=example_registry()):
    render_models100_analysis('unused')
    render_models100_about('unused')
"""
        app = AppTest.from_string(code).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.radio[0].value, "10 новых контрольных демо")
        self.assertAlmostEqual(app.dataframe[0].value.iloc[0]["Изменение, п.п."], -10.)
        self.assertEqual([m.value for m in app.metric], ["100", "76", "10"])
        self.assertTrue(any("разные матчи" in c.value for c in app.caption))
        app.radio[0].set_value("5 прежних контрольных демо").run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(any("не является новой независимой" in c.value for c in app.caption))


if __name__ == "__main__":
    unittest.main()
