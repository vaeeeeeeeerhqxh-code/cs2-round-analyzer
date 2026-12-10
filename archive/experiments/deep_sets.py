"""Small permutation-invariant current-player model; no names or future events.

Preprocessing is fitted only on the selected training states and their living
players. TensorFlow is imported lazily so the data builder remains lightweight.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from equipment_features import PLAYER_COUNT_FIELDS
from tactical_features import TACTICAL_FEATURES

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/position_dataset_70/deep_sets"
SCHEMA_VERSION = 1
ROSTER_SIZE = 10
KEYS = ["demo_sha256", "round", "tick"]
METADATA = ["demo_filename", "demo_sha256", "split", "cohort", "round", "tick", "ct_win"]
NUMERIC_FEATURES = ["world_x", "world_y", "world_z", "hp", "armor", "helmet",
                    "equipment_value", "defuse_kit", "inventory_known", *PLAYER_COUNT_FIELDS]
CATEGORICAL_FEATURES = ["primary_weapon", "secondary_weapon"]
RAW_KEYS = ["player_numeric", *CATEGORICAL_FEATURES, "alive", "side", "state"]
DEFAULT_CONFIG = {"player_widths": [32, 32], "global_width": 32,
                  "head_width": 32, "dropout": .1, "l2": .0001}


def raw_from_frames(states, players):
    """Align exact snapshot keys; preserve arbitrary roster order within frames.

Steam IDs serve only duplicate checking. The order is never a feature and the
model pools symmetrically. No future row, label or identity enters a player.
    """
    if states.duplicated(KEYS).any() or players.duplicated(KEYS + ["steamid"]).any():
        raise ValueError("Duplicate state or player key")
    if not set(TACTICAL_FEATURES + METADATA) <= set(states.columns):
        raise ValueError("Missing frozen state schema")
    if not set(KEYS + ["side", "split", "steamid"] + NUMERIC_FEATURES + CATEGORICAL_FEATURES) <= set(players.columns):
        raise ValueError("Missing current-player schema")
    if not players.side.isin(["CT", "T"]).all():
        raise ValueError("Unknown side")
    state_index = pd.MultiIndex.from_frame(states[KEYS])
    player_index = pd.MultiIndex.from_frame(players[KEYS])
    row_indices = state_index.get_indexer(player_index)
    if (row_indices < 0).any():
        raise ValueError("Player does not match an exact current demo/round/tick")
    counts = np.bincount(row_indices, minlength=len(states))
    if not (counts == ROSTER_SIZE).all():
        raise ValueError("Expected exactly ten roster players per current state")
    if not np.array_equal(players.split.to_numpy(), states.split.to_numpy()[row_indices]):
        raise ValueError("State/player split mismatch")
    order = np.argsort(row_indices, kind="stable")
    arranged = players.iloc[order]
    side = arranged.side.map({"CT": 0, "T": 1}).to_numpy(np.int8).reshape(-1, ROSTER_SIZE)
    if not ((side == 0).sum(axis=1) == 5).all():
        raise ValueError("Expected five CT and five T roster players per state")
    numeric = arranged[NUMERIC_FEATURES].to_numpy(np.float32).reshape(-1, ROSTER_SIZE, len(NUMERIC_FEATURES))
    alive = numeric[:, :, NUMERIC_FEATURES.index("hp")] > 0
    if not np.isfinite(numeric[alive]).all() or not np.isfinite(states[TACTICAL_FEATURES].to_numpy(float)).all():
        raise ValueError("Non-finite living-player/global input")
    for label, number in [("ct", 0), ("t", 1)]:
        if not np.array_equal((alive & (side == number)).sum(axis=1), states[label + "_alive"].to_numpy()):
            raise ValueError("Living-player counts differ from original state")
    numeric[~alive] = 0
    raw = {"player_numeric": numeric, "alive": alive, "side": side,
           "state": states[TACTICAL_FEATURES].to_numpy(np.float32)}
    for field in CATEGORICAL_FEATURES:
        if arranged.loc[alive.reshape(-1), field].isna().any():
            raise ValueError("Missing living-player weapon slot")
        value = arranged[field].fillna("").astype(str).to_numpy(dtype=str).reshape(-1, ROSTER_SIZE)
        value[~alive] = ""
        raw[field] = value
    validate_raw(raw)
    return raw


def validate_raw(raw):
    if set(raw) != set(RAW_KEYS):
        raise ValueError("Unexpected raw input keys")
    n = len(raw["state"])
    expected = {"player_numeric": (n, ROSTER_SIZE, len(NUMERIC_FEATURES)),
                "state": (n, len(TACTICAL_FEATURES)),
                **{key: (n, ROSTER_SIZE) for key in ["alive", "side", *CATEGORICAL_FEATURES]}}
    if any(raw[key].shape != shape or raw[key].dtype.hasobject for key, shape in expected.items()):
        raise ValueError("Invalid raw shape/object array")
    if raw["alive"].dtype != bool or not np.isin(raw["side"], [0, 1]).all():
        raise ValueError("Invalid alive/side mask")
    if not ((raw["side"] == 0).sum(axis=1) == 5).all():
        raise ValueError("Invalid five-per-side roster")
    if not np.isfinite(raw["state"]).all() or not np.isfinite(raw["player_numeric"][raw["alive"]]).all():
        raise ValueError("Non-finite live input")
    return raw


def load_raw(path=DATA / "player_data.npz"):
    with np.load(path, allow_pickle=False) as source:
        raw = {name: source[name].copy() for name in source.files}
    return validate_raw(raw)


def _indices(raw, indices):
    values = np.arange(len(raw["state"])) if indices is None else np.asarray(indices)
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer) or (values < 0).any() or (values >= len(raw["state"])).any():
        raise ValueError("Invalid row indices")
    return values


def _statistics(values):
    if not len(values):
        raise ValueError("Empty preprocessing fit partition")
    mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = values.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.
    return mean, scale


def fit_preprocessor(raw, fit_indices):
    indices = _indices(raw, fit_indices)
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Repeated fit state")
    live = raw["alive"][indices]
    player_mean, player_scale = _statistics(raw["player_numeric"][indices][live])
    state_mean, state_scale = _statistics(raw["state"][indices])
    vocabularies = {field: sorted(np.unique(raw[field][indices][live]).tolist())
                    for field in CATEGORICAL_FEATURES}
    return {"schema_version": SCHEMA_VERSION, "numeric_features": NUMERIC_FEATURES.copy(),
            "state_features": list(TACTICAL_FEATURES), "vocabularies": vocabularies,
            "player_mean": player_mean, "player_scale": player_scale,
            "state_mean": state_mean, "state_scale": state_scale,
            "fit_states": len(indices), "fit_live_player_rows": int(live.sum()),
            "player_width": len(NUMERIC_FEATURES) + sum(len(v) + 1 for v in vocabularies.values()),
            "unknown_category_index": 0, "dead_players": "zeroed and excluded from pooling/scaler/vocab fit"}


def validate_preprocessor(preprocessing):
    if (preprocessing.get("schema_version") != SCHEMA_VERSION
            or preprocessing.get("numeric_features") != NUMERIC_FEATURES
            or preprocessing.get("state_features") != list(TACTICAL_FEATURES)
            or preprocessing.get("unknown_category_index") != 0):
        raise ValueError("Preprocessing schema changed")
    vocabularies = preprocessing.get("vocabularies", {})
    if set(vocabularies) != set(CATEGORICAL_FEATURES):
        raise ValueError("Weapon vocabularies missing")
    for values in vocabularies.values():
        if (not isinstance(values, list) or any(not isinstance(v, str) for v in values)
                or values != sorted(set(values))):
            raise ValueError("Invalid weapon vocabulary")
    width = len(NUMERIC_FEATURES) + sum(len(v) + 1 for v in vocabularies.values())
    if preprocessing.get("player_width") != width:
        raise ValueError("Player input width changed")
    for prefix, size in [("player", len(NUMERIC_FEATURES)), ("state", len(TACTICAL_FEATURES))]:
        mean, scale = preprocessing[prefix + "_mean"], preprocessing[prefix + "_scale"]
        if mean.shape != (size,) or scale.shape != (size,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Invalid scaler")
    return preprocessing


def transform(raw, preprocessing, indices=None):
    validate_preprocessor(preprocessing)
    indices = _indices(raw, indices)
    live, sides = raw["alive"][indices], raw["side"][indices]
    # Mask BEFORE scaling too: dead source values can be stale/NaN.
    numeric = np.where(live[:, :, None], raw["player_numeric"][indices], 0)
    parts = [(numeric - preprocessing["player_mean"]) / preprocessing["player_scale"]]
    for field in CATEGORICAL_FEATURES:
        vocabulary = preprocessing["vocabularies"][field]
        lookup = {value: index + 1 for index, value in enumerate(vocabulary)}
        names = raw[field][indices]
        ids = np.fromiter((lookup.get(value, 0) for value in names.flat), dtype=np.int32, count=names.size).reshape(names.shape)
        parts.append(np.eye(len(vocabulary) + 1, dtype=np.float32)[ids])
    encoded = np.concatenate(parts, axis=-1).astype(np.float32)
    encoded[~live] = 0
    state = ((raw["state"][indices] - preprocessing["state_mean"]) / preprocessing["state_scale"]).astype(np.float32)
    inputs = {"players": encoded, "ct_mask": (live & (sides == 0))[:, :, None].astype(np.float32),
              "t_mask": (live & (sides == 1))[:, :, None].astype(np.float32), "state": state}
    if not all(np.isfinite(value).all() for value in inputs.values()):
        raise ValueError("Non-finite transformed inputs")
    return inputs


def save_preprocessor(preprocessing, folder):
    validate_preprocessor(preprocessing)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / "preprocessing.npz", folder / "feature_schema.json"]
    if any(path.exists() for path in files):
        raise ValueError("Preprocessing already exists; preserve it")
    keys = ["player_mean", "player_scale", "state_mean", "state_scale"]
    np.savez_compressed(files[0], **{key: preprocessing[key] for key in keys})
    schema = {key: value for key, value in preprocessing.items() if key not in keys}
    files[1].write_text(json.dumps(schema, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_preprocessor(folder):
    folder = Path(folder)
    preprocessing = json.loads((folder / "feature_schema.json").read_text(encoding="utf-8"))
    with np.load(folder / "preprocessing.npz", allow_pickle=False) as source:
        if set(source.files) != {"player_mean", "player_scale", "state_mean", "state_scale"}:
            raise ValueError("Invalid preprocessing archive")
        preprocessing.update({name: source[name].copy() for name in source.files})
    return validate_preprocessor(preprocessing)


def make_model(tf, player_width, seed=42, config=None):
    settings = DEFAULT_CONFIG | (config or {})
    if set(settings) != set(DEFAULT_CONFIG) or len(settings["player_widths"]) != 2:
        raise ValueError("Unexpected architecture configuration")
    tf.keras.utils.set_random_seed(seed)
    layers = tf.keras.layers
    regularizer = tf.keras.regularizers.L2(settings["l2"])
    inputs = {"players": layers.Input((ROSTER_SIZE, player_width), name="players"),
              "ct_mask": layers.Input((ROSTER_SIZE, 1), name="ct_mask"),
              "t_mask": layers.Input((ROSTER_SIZE, 1), name="t_mask"),
              "state": layers.Input((len(TACTICAL_FEATURES),), name="state")}
    encoded = inputs["players"]
    for number, width in enumerate(settings["player_widths"], 1):
        encoded = layers.Dense(width, activation="relu", kernel_regularizer=regularizer,
                               name=f"shared_player_{number}")(encoded)
    pooled = []
    for side in ["ct", "t"]:
        masked = layers.Multiply(name=f"{side}_alive_mask")([encoded, inputs[side + "_mask"]])
        average = layers.GlobalAveragePooling1D(name=f"{side}_roster_mean")(masked)
        pooled.append(layers.Rescaling(ROSTER_SIZE, name=f"{side}_sum")(average))
    global_state = layers.Dense(settings["global_width"], activation="relu", kernel_regularizer=regularizer,
                                name="global_state")(inputs["state"])
    joined = layers.Concatenate(name="players_and_state")([*pooled, global_state])
    head = layers.Dense(settings["head_width"], activation="relu", kernel_regularizer=regularizer,
                        name="combined_hidden")(joined)
    head = layers.Dropout(settings["dropout"], name="head_dropout")(head)
    output = layers.Dense(1, activation="sigmoid", name="ct_probability")(head)
    return tf.keras.Model(inputs=inputs, outputs=output, name="deep_sets")


def prediction_function(model, tf):
    specs = {tensor.name.split(":")[0]: tf.TensorSpec((None, *tensor.shape[1:]), tf.float32)
             for tensor in model.inputs}
    @tf.function(input_signature=[specs], reduce_retracing=True)
    def predict(inputs):
        return model(inputs, training=False)[:, 0]
    return predict


def predict_inputs(inputs, predict_fn, batch_size=256):
    n = len(inputs["state"])
    if not n:
        return np.empty(0, dtype=np.float32)
    return np.concatenate([np.asarray(predict_fn({key: value[start:start + batch_size]
        for key, value in inputs.items()})) for start in range(0, n, batch_size)]).astype(np.float32)


class DeepSetsPredictor:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.preprocessing = self.model = self._predict = None

    def load(self):
        import tensorflow as tf
        self.preprocessing = load_preprocessor(self.folder)
        self.model = tf.keras.models.load_model(self.folder / "model.keras", compile=False)
        shapes = {tensor.name.split(":")[0]: tuple(tensor.shape[1:]) for tensor in self.model.inputs}
        expected = {"players": (ROSTER_SIZE, self.preprocessing["player_width"]),
                    "ct_mask": (ROSTER_SIZE, 1), "t_mask": (ROSTER_SIZE, 1),
                    "state": (len(TACTICAL_FEATURES),)}
        if shapes != expected or tuple(self.model.output_shape) != (None, 1):
            raise ValueError("Model/preprocessing input contract differs")
        self._predict = prediction_function(self.model, tf)
        return self

    def predict(self, raw, indices=None, batch_size=256):
        if self.model is None:
            self.load()
        return predict_inputs(transform(raw, self.preprocessing, indices), self._predict, batch_size)
