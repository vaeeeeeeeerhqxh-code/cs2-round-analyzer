"""Focused calibration invariants; no project-model training in unit tests."""

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from probability_calibration import (SigmoidMapper, CalibratedProbabilityModel,
                                    calibration_bins, calibration_selected, probability_logits)


class CalibrationTests(unittest.TestCase):
    def test_mapper_corrects_known_overconfidence_and_preserves_order(self):
        rng = np.random.default_rng(912)
        z = rng.normal(size=8000)
        y = rng.binomial(1, expit(.55 * z - .25))
        raw = expit(z)
        mapper = SigmoidMapper.fit(raw, y)
        self.assertAlmostEqual(mapper.slope, .55, delta=.08)
        self.assertAlmostEqual(mapper.intercept, -.25, delta=.08)
        ordered = mapper.transform(np.linspace(0, 1, 1001))
        self.assertTrue((np.diff(ordered) >= 0).all())
        self.assertTrue(np.isfinite(ordered).all())

    def test_bad_probabilities_and_target_are_rejected(self):
        for p in [[-.01, .5], [.5, 1.1], [np.nan, .5], [[.5, .5]]]:
            with self.assertRaises(ValueError):
                probability_logits(p)
        with self.assertRaises(ValueError):
            SigmoidMapper.fit([.2, .8], [1, 1])
        with self.assertRaises(ValueError):
            SigmoidMapper.fit([.2, .8], [0, 1], [1, 0])

    def test_weights_change_calibration_fit(self):
        p = np.tile([.2, .8], 100)
        y = np.tile([0, 1, 1, 1], 50)
        a = SigmoidMapper.fit(p, y)
        b = SigmoidMapper.fit(p, y, np.where(y == 0, 5., 1.))
        self.assertLess(b.transform([.5])[0], a.transform([.5])[0])

    def test_wrapper_order_and_saved_roundtrip(self):
        x = pd.DataFrame({"a": [-2., -1., 1., 2.], "b": [1., 0., 1., 0.]})
        base = LogisticRegression().fit(x, [0, 0, 1, 1])
        wrapped = CalibratedProbabilityModel(base, SigmoidMapper(.8, -.2), ["a", "b"])
        expected = wrapped.predict_proba(x)
        np.testing.assert_array_equal(expected, wrapped.predict_proba(x[["b", "a"]]))
        np.testing.assert_allclose(expected.sum(axis=1), 1.)
        with self.assertRaises(KeyError):
            wrapped.predict_proba(x[["a"]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            joblib.dump(wrapped, path)
            np.testing.assert_array_equal(expected, joblib.load(path).predict_proba(x))

    def test_bin_endpoints_and_counts(self):
        result = calibration_bins([0, 0, 1, 1], [0, .25, .75, 1])
        self.assertEqual(sum(r["states"] for r in result), 4)
        self.assertEqual(result[0]["bin"], 0)
        self.assertEqual(result[-1]["bin"], 9)

    def test_selection_needs_consistent_probability_gain(self):
        base = {"brier": .16, "round_weighted_brier": .15, "log_loss": .5, "accuracy": .75}
        good = {"brier": .158, "round_weighted_brier": .148, "log_loss": .49, "accuracy": .749}
        folds = [{"baseline": base, "calibrated": good} for _ in range(5)]
        self.assertTrue(calibration_selected(base, good, folds)[0])
        bad = {**good, "accuracy": .73}
        self.assertFalse(calibration_selected(base, bad, folds)[0])
        self.assertFalse(calibration_selected(base, {**good, "brier": .1599}, folds)[0])


if __name__ == "__main__":
    unittest.main()
