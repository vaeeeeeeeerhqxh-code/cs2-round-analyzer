"""Two-parameter monotone sigmoid calibration with a portable sklearn-style API.

The mapper is fitted to held-out probabilities, never to in-sample base scores.
It changes probabilities, not the feature definitions or the old base estimator.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def probability_logits(probability):
    p = np.asarray(probability, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected a finite one-dimensional probability vector")
    return logit(np.clip(p, 1e-8, 1 - 1e-8))


@dataclass
class SigmoidMapper:
    slope: float
    intercept: float
    objective: float = 0.0
    iterations: int = 0

    @classmethod
    def fit(cls, probability, target, sample_weight=None):
        z = probability_logits(probability)
        y = np.asarray(target, dtype=float)
        w = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if y.shape != z.shape or w.shape != z.shape or set(np.unique(y)) != {0., 1.}:
            raise ValueError("Both binary classes and aligned weights are required")
        if not np.isfinite(w).all() or (w <= 0).any():
            raise ValueError("Weights must be finite and positive")
        w = w / w.sum()

        def loss_and_gradient(parameters):
            a, b = parameters
            score = a * z + b
            error = expit(score) - y
            # Fixed tiny penalty only stabilizes nearly separable calibration data.
            loss = np.sum(w * (np.logaddexp(0, score) - y * score)) + 1e-6 * a * a
            gradient = np.array([np.sum(w * error * z) + 2e-6 * a, np.sum(w * error)])
            return float(loss), gradient

        result = minimize(loss_and_gradient, [1., 0.], jac=True, method="L-BFGS-B",
                          bounds=[(0., None), (None, None)],
                          options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-9})
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError("Sigmoid calibration did not converge: " + str(result.message))
        return cls(float(result.x[0]), float(result.x[1]), float(result.fun), int(result.nit))

    def transform(self, probability):
        return expit(self.slope * probability_logits(probability) + self.intercept)


class CalibratedProbabilityModel:
    """Use like an estimator: predict_proba(X), classes_, predict(X).

    X must contain the same named feature columns as the original model. Columns
    are selected in the frozen order and missing columns cause an explicit error.
    """

    def __init__(self, base_model, mapper, features):
        self.base_model = base_model
        self.mapper = mapper
        self.features = list(features)
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        frame = X[self.features]
        raw = self.base_model.predict_proba(frame)[:, list(self.base_model.classes_).index(1)]
        calibrated = self.mapper.transform(raw)
        return np.column_stack([1 - calibrated, calibrated])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= .5).astype(int)


def calibration_bins(target, probability, bins=10):
    y, p = np.asarray(target, dtype=int), np.asarray(probability, dtype=float)
    probability_logits(p)
    if y.shape != p.shape:
        raise ValueError("Targets and probabilities must align")
    membership = np.minimum((p * bins).astype(int), bins - 1)
    result = []
    for number in range(bins):
        mask = membership == number
        if mask.any():
            result.append({"bin": number, "lower": number / bins, "upper": (number + 1) / bins,
                           "states": int(mask.sum()), "mean_probability": float(p[mask].mean()),
                           "observed_frequency": float(y[mask].mean())})
    return result


def calibration_selected(baseline, candidate, folds):
    """Frozen training-only guardrails; control metrics are not accepted here."""
    checks = {
        "brier_improved_at_least_0_0005": baseline["brier"] - candidate["brier"] >= .0005,
        "round_weighted_brier_not_worse": candidate["round_weighted_brier"] <= baseline["round_weighted_brier"] + 1e-6,
        "log_loss_not_worse": candidate["log_loss"] <= baseline["log_loss"] + 1e-6,
        "accuracy_loss_at_most_half_percentage_point": candidate["accuracy"] >= baseline["accuracy"] - .005,
        "brier_better_in_at_least_three_folds": sum(f["calibrated"]["brier"] < f["baseline"]["brier"] for f in folds) >= 3,
    }
    return all(checks.values()), checks
