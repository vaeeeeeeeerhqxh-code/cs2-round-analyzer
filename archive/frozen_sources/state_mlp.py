"""Load the standalone snapshot MLP without refitting any preprocessing."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def prediction_function(model, tf, width):
    @tf.function(input_signature=[tf.TensorSpec((None, width), tf.float32)])
    def predict(values):
        return model(values, training=False)[:, 0]
    return predict


def predict_scaled(values, predict_fn, batch_size=128):
    if len(values) == 0:
        return np.empty(0, dtype=np.float32)
    return np.concatenate([predict_fn(values[start:start + batch_size]).numpy()
                           for start in range(0, len(values), batch_size)])


class StateMLPPredictor:
    """Return P(CT wins) from current-state features in their saved order."""

    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self.features = []
        self.model = None
        self.mean = self.scale = self._predict = None

    def load(self):
        # TensorFlow stays optional until a neural model is actually requested.
        import tensorflow as tf
        schema = json.loads((self.model_dir / "feature_schema.json").read_text(encoding="utf-8"))
        self.features = schema["features"]
        forbidden = {"ct_win", "split", "cohort", "round", "tick", "demo_filename", "demo_sha256"}
        if not self.features or len(set(self.features)) != len(self.features) or forbidden.intersection(self.features):
            raise ValueError("Invalid MLP predictor feature schema")
        with np.load(self.model_dir / "state_scaler.npz", allow_pickle=False) as scaler:
            self.mean, self.scale = scaler["mean"].copy(), scaler["scale"].copy()
        width = len(self.features)
        if (self.mean.shape != (width,) or self.scale.shape != (width,)
                or not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all()
                or (self.scale <= 0).any()):
            raise ValueError("Invalid saved MLP scaler")
        self.model = tf.keras.models.load_model(self.model_dir / "model.keras", compile=False)
        if tuple(self.model.input_shape) != (None, width) or tuple(self.model.output_shape) != (None, 1):
            raise ValueError("MLP model and feature schema disagree")
        self._predict = prediction_function(self.model, tf, width)
        return self

    def predict(self, states):
        if self.model is None:
            self.load()
        frame = states if isinstance(states, pd.DataFrame) else pd.DataFrame(states)
        if len(frame) == 0:
            return np.empty(0, dtype=np.float32)
        values = frame[self.features].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("MLP requires finite current-state features")
        scaled = ((values - self.mean) / self.scale).astype(np.float32)
        return predict_scaled(scaled, self._predict)
