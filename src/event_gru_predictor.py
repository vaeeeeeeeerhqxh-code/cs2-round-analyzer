"""Optional TensorFlow GRU adapter. Importing this module does not load TF."""

from pathlib import Path

import numpy as np

from event_tokenizer import EventTokenizer, batches


def input_signature(tf, state_width=36):
    result = {name: tf.TensorSpec((None, None), tf.int32) for name in
              ["event_type", "weapon", "grenade", "side", "actor", "target"]}
    result["event_numbers"] = tf.TensorSpec((None, None, 10), tf.float32)
    result["state"] = tf.TensorSpec((None, int(state_width)), tf.float32)
    return result


def state_input_width(model):
    for tensor in model.inputs:
        if tensor.name.split(":", 1)[0].split("/")[-1] == "state":
            return int(tensor.shape[-1])
    raise ValueError("Model has no named state input")


def prediction_function(model, tf):
    @tf.function(input_signature=[input_signature(tf, state_input_width(model))])
    def predict(inputs):
        return tf.reshape(model(inputs, training=False), [-1])
    return predict


def predict_encoded(model, encoded, indices=None, batch_size=128, tf=None, predict_fn=None):
    if tf is None:
        import tensorflow as tf
    predict = predict_fn if predict_fn is not None else prediction_function(model, tf)
    indices = np.arange(len(encoded.lengths)) if indices is None else np.asarray(indices)
    result = np.empty(len(encoded.lengths), dtype=np.float64)
    for batch in batches(encoded, indices, batch_size):
        result[batch] = predict(encoded.inputs(batch)).numpy()
    return result[indices]


class EventGRUPredictor:
    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self.tokenizer = EventTokenizer.load(self.model_dir)
        self.model = None
        self._tf = None

    def load(self):
        if self.model is None:
            try:
                import tensorflow as tf
            except ImportError as error:
                raise RuntimeError("Для GRU установите requirements-neural.txt в выбранное окружение Python") from error
            self._tf = tf
            loaded = tf.keras.models.load_model(self.model_dir / "model.keras", compile=False)
            if state_input_width(loaded) != len(self.tokenizer.state_features) + 2:
                raise ValueError("GRU state input and saved tokenizer do not agree")
            self.model = loaded
        return self

    def predict(self, states, events):
        if len(states) == 0:
            return np.empty(0, dtype=float)
        self.load()
        encoded = self.tokenizer.transform(states.reset_index(drop=True), events)
        return predict_encoded(self.model, encoded, tf=self._tf)
