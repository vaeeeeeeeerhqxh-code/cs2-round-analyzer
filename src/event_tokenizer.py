"""Causal structured-event encoding shared by GRU training and prediction."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from position_features import BASE_FEATURES, POSITION_FEATURES

STATE_FEATURES = BASE_FEATURES + POSITION_FEATURES
CATEGORICAL_FEATURES = ["event_type", "weapon", "grenade", "side", "actor", "target"]
NUMERIC_FEATURES = ["x", "y", "position_known", "target_x", "target_y",
                    "target_position_known", "damage", "headshot", "elapsed", "delta_time"]
DEFAULT_TYPES = {name: i for i, name in enumerate([
    "PAD", "START", "UNK", "KILL", "DAMAGE", "BLIND", "GRENADE_THROW",
    "SMOKE_START", "FIRE_START", "BOMB_DROP", "BOMB_PICKUP", "BOMB_PLANT",
    "BOMB_BEGIN_PLANT", "BOMB_ABORT_PLANT",
])}


def _text(value):
    return str(value or "").lower().removeprefix("weapon_")


@dataclass
class EncodedSequences:
    categoricals: np.ndarray
    numbers: np.ndarray
    states: np.ndarray
    lengths: np.ndarray
    full_lengths: np.ndarray
    round_ids: np.ndarray

    def inputs(self, indices, permutations=None):
        length = max(1, int(self.lengths[indices].max()))
        cats = self.categoricals[indices, :length].astype(np.int32)
        if permutations is not None:
            maps = permutations[self.round_ids[indices]]
            cats[:, :, 4] = np.take_along_axis(maps, cats[:, :, 4], axis=1)
            cats[:, :, 5] = np.take_along_axis(maps, cats[:, :, 5], axis=1)
        result = {name: cats[:, :, i] for i, name in enumerate(CATEGORICAL_FEATURES)}
        result["event_numbers"] = self.numbers[indices, :length]
        result["state"] = self.states[indices]
        return result


class EventTokenizer:
    """Known event ontology plus train-only weapon vocabularies and state scaling.

    Each event is one timestep; its fields have separate embeddings. Unknown
    categorical values map to UNK. Padding is type=0 and never a real event.
    """

    def __init__(self, max_events=256, state_features=None):
        if not 1 <= max_events <= 32767:
            raise ValueError("max_events must be between 1 and 32767")
        self.max_events = int(max_events)
        self.state_features = list(STATE_FEATURES if state_features is None else state_features)
        forbidden = {"ct_win", "round_end_reason", "winner", "winner_side", "demo_filename",
                     "demo_sha256", "split", "cohort", "round", "tick", "steamid", "name"}
        if (not self.state_features or len(self.state_features) != len(set(self.state_features))
                or forbidden.intersection(self.state_features)):
            raise ValueError("State features must be a unique, nonempty predictor-only list")
        self.event_types = dict(DEFAULT_TYPES)
        self.weapon = {"PAD": 0, "UNK": 1}
        self.grenade = {"PAD": 0, "UNK": 1}
        self.state_mean = None
        self.state_scale = None

    def fit(self, states, events):
        allowed = set(states.demo_sha256)
        if not set(events.demo_sha256) <= allowed:
            raise ValueError("Tokenizer fit received events outside its training demos")
        for field in ("weapon", "grenade"):
            values = sorted({_text(v) for v in events[field].fillna("") if _text(v)})
            setattr(self, field, {"PAD": 0, "UNK": 1, **{v: i + 2 for i, v in enumerate(values)}})
        _, auxiliary = self._prefixes(states, events)
        values = np.column_stack([states[self.state_features].to_numpy(dtype=np.float32), auxiliary])
        if not np.isfinite(values).all():
            raise ValueError("Non-finite state features")
        self.state_mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.state_scale = values.std(axis=0, dtype=np.float64).astype(np.float32)
        self.state_scale[self.state_scale < 1e-6] = 1
        return self

    def _event_arrays(self, events):
        groups = {}
        # Stable same-tick order is fixed by the extractor. It is not a claim
        # about a physical subtick order across separate event families.
        for key, frame in events.groupby(["demo_sha256", "round"], sort=False):
            frame = frame.sort_values("tick", kind="stable")
            elapsed = frame.elapsed.to_numpy(dtype=np.float64)
            cats = np.column_stack([
                [self.event_types.get("START" if v == "ROUND_START" else v, 2) for v in frame.event_type],
                [self.weapon.get(_text(v), 1) for v in frame.weapon.fillna("")],
                [self.grenade.get(_text(v), 1) for v in frame.grenade.fillna("")],
                frame.side.to_numpy(dtype=int), frame.actor_slot.to_numpy(dtype=int),
                frame.target_slot.to_numpy(dtype=int),
            ]).astype(np.uint16)
            if (cats[:, 3] > 2).any() or (cats[:, 4:] > 10).any():
                raise ValueError("Invalid side or participant slot")
            numbers = np.column_stack([
                frame.x, frame.y, frame.position_known, frame.target_x, frame.target_y,
                frame.target_position_known, np.clip(frame.damage.to_numpy(dtype=float), 0, 100) / 100,
                frame.headshot, elapsed / 180,
                np.diff(elapsed, prepend=0) / 30,
            ]).astype(np.float32)
            if not np.isfinite(numbers).all() or (np.diff(elapsed) < 0).any():
                raise ValueError("Invalid numeric events or event chronology")
            groups[key] = (frame.tick.to_numpy(dtype=np.int64), elapsed, cats, numbers)
        return groups

    def _prefixes(self, states, events):
        groups = self._event_arrays(events)
        prefixes, auxiliary = [], np.zeros((len(states), 2), dtype=np.float32)
        for i, row in enumerate(states.itertuples()):
            key = (row.demo_sha256, row.round)
            if key not in groups:
                raise ValueError(f"No complete event stream for {key}")
            ticks, times, cats, numbers = groups[key]
            end = int(np.searchsorted(ticks, row.tick, side="right"))
            if end < 1:
                raise ValueError(f"No START token at query {key}/{row.tick}")
            start = max(0, end - self.max_events)
            prefixes.append((cats[start:end], numbers[start:end], end))
            auxiliary[i] = [max(0, float(row.elapsed) - times[end - 1]) / 180,
                            np.log1p(end) / np.log1p(self.max_events)]
        return prefixes, auxiliary

    def transform(self, states, events):
        if self.state_mean is None:
            raise ValueError("Tokenizer is not fitted")
        prefixes, auxiliary = self._prefixes(states, events)
        n = len(states)
        cats = np.zeros((n, self.max_events, 6), dtype=np.uint16)
        numbers = np.zeros((n, self.max_events, len(NUMERIC_FEATURES)), dtype=np.float32)
        lengths, full_lengths = np.zeros(n, dtype=np.int16), np.zeros(n, dtype=np.int32)
        for i, (cat, num, full) in enumerate(prefixes):
            lengths[i], full_lengths[i] = len(cat), full
            cats[i, :len(cat)] = cat
            numbers[i, :len(cat)] = num
        values = np.column_stack([states[self.state_features].to_numpy(dtype=np.float32), auxiliary])
        values = ((values - self.state_mean) / self.state_scale).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite scaled states")
        keys = pd.MultiIndex.from_frame(states[["demo_sha256", "round"]])
        round_ids = pd.factorize(keys, sort=True)[0].astype(np.int32)
        return EncodedSequences(cats, numbers, values, lengths, full_lengths, round_ids)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 1, "max_events": self.max_events,
                   "event_types": self.event_types, "weapon": self.weapon, "grenade": self.grenade,
                   "categorical_features": CATEGORICAL_FEATURES, "numeric_features": NUMERIC_FEATURES,
                   "state_features": self.state_features,
                   "derived_state_features": ["event_age", "log_prefix_event_count"],
                   "policy": "last max_events events with event.tick <= query.tick; right padding; reset each round",
                   "numeric_scales": {"damage": 100, "elapsed": 180, "delta_time": 30, "event_age": 180},
                   "identity_policy": "round-local participant slots, no names or SteamIDs; within-side permutations during training"}
        (folder / "tokenizer.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez(folder / "state_scaler.npz", mean=self.state_mean, scale=self.state_scale)

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        payload = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
        if (payload["numeric_features"] != NUMERIC_FEATURES
                or payload.get("categorical_features") != CATEGORICAL_FEATURES
                or payload.get("derived_state_features") != ["event_age", "log_prefix_event_count"]):
            raise ValueError("Unsupported tokenizer feature schema")
        tokenizer = cls(payload["max_events"], state_features=payload["state_features"])
        for name in ("event_types", "weapon", "grenade"):
            setattr(tokenizer, name, payload[name])
        with np.load(folder / "state_scaler.npz") as values:
            tokenizer.state_mean, tokenizer.state_scale = values["mean"], values["scale"]
        width = len(tokenizer.state_features) + 2
        if (tokenizer.state_mean.shape != (width,) or tokenizer.state_scale.shape != (width,)
                or not np.isfinite(tokenizer.state_mean).all()
                or not np.isfinite(tokenizer.state_scale).all() or (tokenizer.state_scale <= 0).any()):
            raise ValueError("Invalid saved state scaler")
        return tokenizer


def batches(encoded, indices, batch_size, shuffle=False, seed=42):
    """Length buckets trim padding without changing sample weights or labels."""
    rng = np.random.default_rng(seed)
    result = []
    bounds = [0, 16, 32, 64, 128, encoded.categoricals.shape[1]]
    bounds = sorted(set(bounds))
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        chosen = np.asarray(indices)[(encoded.lengths[indices] > lo) & (encoded.lengths[indices] <= hi)]
        if shuffle:
            rng.shuffle(chosen)
        result.extend(chosen[i:i + batch_size] for i in range(0, len(chosen), batch_size))
    if shuffle:
        rng.shuffle(result)
    return result
