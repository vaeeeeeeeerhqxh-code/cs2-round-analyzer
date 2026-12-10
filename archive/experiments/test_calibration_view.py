"""Verify UI values and its safe missing/invalid result handling."""

import json
from pathlib import Path
import tempfile
import unittest

from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from calibration_view import (read_calibration, calibration_rows, calibration_curve_rows,
                              calibration_revision, replay_calibration)


ROOT = Path(__file__).resolve().parent


class CalibrationViewTests(unittest.TestCase):
    def test_missing_experiment(self):
        with tempfile.TemporaryDirectory() as path:
            self.assertIsNone(read_calibration(path))
            self.assertEqual(calibration_revision(path), ())
            with self.assertRaises(FileNotFoundError):
                replay_calibration(path)

    def test_saved_table_and_curve_cover_all_states(self):
        report = read_calibration(ROOT)
        self.assertEqual(report["counts"]["train_demos"], 56)
        rows = calibration_rows(report)
        self.assertEqual(len(rows), 6)
        self.assertAlmostEqual(rows.iloc[0]["Accuracy, %"], 75.4954401964223)
        self.assertAlmostEqual(rows.iloc[1]["Brier ↓"], report["oof"]["calibrated"]["brier"])
        for cohort in ("oof", "control9", "control5"):
            curve = calibration_curve_rows(report, cohort)
            self.assertTrue(curve.groupby("Вариант")["Состояний"].sum().eq(report[cohort]["baseline"]["states"]).all())

    def test_replay_adapter_has_correct_control_metrics(self):
        mapper, metrics = replay_calibration(ROOT)
        report = read_calibration(ROOT)
        self.assertEqual(metrics["test_matches"], 9)
        self.assertEqual(metrics["train_matches"], 56)
        self.assertEqual(metrics["test_accuracy"], report["control9"]["calibrated"]["accuracy"])
        self.assertEqual(metrics["dataset_demos"], 70)
        np.testing.assert_allclose(mapper.transform([.5]), [.50555563416], atol=1e-9)

    def test_invalid_metric_rejected(self):
        from calibration_view import _read
        def bad_read(path):
            result = _read(path)
            if Path(path).name == "comparison.json":
                result["control9"]["calibrated"]["accuracy"] = float("nan")
            return result
        with patch("calibration_view._read", side_effect=bad_read):
            with self.assertRaises(ValueError):
                read_calibration(ROOT)

    def test_streamlit_controls_render_actual_results(self):
        code = "from calibration_view import render_calibration_analysis\n" + f"render_calibration_analysis({str(ROOT)!r})"
        app = AppTest.from_string(code).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe), 1)
        self.assertEqual(len(app.dataframe[0].value), 6)
        self.assertEqual(app.radio[0].value, "9 контрольных демо")
        app.radio[0].set_value("5 контрольных демо").run(timeout=30)
        self.assertFalse(app.exception)
        self.assertIn("Независимая проверка", " ".join(c.value for c in app.caption))


if __name__ == "__main__":
    unittest.main()
