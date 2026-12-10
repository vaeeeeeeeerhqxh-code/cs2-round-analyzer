"""Input causality, fit-only preprocessing and set-invariance regression tests."""

import copy
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

from deep_sets import (NUMERIC_FEATURES, TACTICAL_FEATURES, METADATA, raw_from_frames,
    fit_preprocessor, transform, save_preprocessor, load_preprocessor, make_model,
    prediction_function, predict_inputs, DeepSetsPredictor)


def frames():
    states, players = [], []
    for sample in range(3):
        state = {field: float(sample + 1) for field in TACTICAL_FEATURES}
        state.update(demo_filename=f"demo{sample}.dem", demo_sha256=f"sha{sample}",
            split="train" if sample < 2 else "test", cohort="fixture", round=1,
            tick=100 + sample, ct_win=sample % 2, ct_alive=4, t_alive=5)
        states.append(state)
        for index in range(10):
            player = {field: float(index + sample + 1) for field in NUMERIC_FEATURES}
            player.update(demo_sha256=state["demo_sha256"], round=1, tick=state["tick"],
                split=state["split"], steamid=f"player{index}", name="ignored",
                side="CT" if index < 5 else "T", hp=0 if index == 0 else 100,
                world_x=index * 20 + sample, world_y=index * -30, world_z=sample * 10,
                primary_weapon="ak47" if sample < 2 else "ONLY_TEST_WEAPON", secondary_weapon="glock")
            players.append(player)
    return pd.DataFrame(states), pd.DataFrame(players)


class DataAndPreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.states, self.players = frames()
        self.raw = raw_from_frames(self.states, self.players)

    def test_current_alignment_global_schema_and_dead_zero(self):
        self.assertEqual(self.raw["player_numeric"].shape, (3, 10, 23))
        np.testing.assert_array_equal(self.raw["state"], self.states[TACTICAL_FEATURES].to_numpy(np.float32))
        self.assertTrue((self.raw["player_numeric"][:, 0] == 0).all())
        self.assertTrue((self.raw["primary_weapon"][:, 0] == "").all())
        self.assertFalse(self.raw["alive"][:, 0].any())
        shuffled_states = self.states.iloc[[2, 0, 1]].reset_index(drop=True)
        reordered = raw_from_frames(shuffled_states, self.players)
        np.testing.assert_array_equal(reordered["player_numeric"], self.raw["player_numeric"][[2, 0, 1]])

    def test_duplicate_missing_foreign_tick_and_split_rejected(self):
        bad_players = [pd.concat([self.players, self.players.iloc[[0]]], ignore_index=True),
                       self.players.iloc[1:].copy()]
        for change in [{"tick": 999}, {"split": "wrong"}, {"side": "UNKNOWN"}, {"side": "T"}]:
            changed = self.players.copy()
            for key, value in change.items():
                changed.loc[0, key] = value
            bad_players.append(changed)
        for rows in bad_players:
            with self.subTest(size=len(rows)), self.assertRaises(ValueError):
                raw_from_frames(self.states, rows)
        with self.assertRaises(ValueError):
            raw_from_frames(pd.concat([self.states, self.states.iloc[[0]]]), self.players)

    def test_only_live_fit_rows_determine_scalers_and_vocabulary(self):
        prep = fit_preprocessor(self.raw, [0, 1])
        live = self.raw["player_numeric"][:2][self.raw["alive"][:2]]
        np.testing.assert_allclose(prep["player_mean"], live.astype(np.float64).mean(axis=0), rtol=1e-6)
        self.assertEqual(prep["fit_states"], 2)
        self.assertEqual(prep["fit_live_player_rows"], 18)
        self.assertEqual(prep["vocabularies"]["primary_weapon"], ["ak47"])
        changed = {key: value.copy() for key, value in self.raw.items()}
        changed["player_numeric"][2] += 1e8
        changed["state"][2] += 1e8
        changed["primary_weapon"][2] = "OTHER_ONLY_TEST"
        changed["player_numeric"][:2, 0] = 1e9
        changed["primary_weapon"][:2, 0] = "DEAD_UNSEEN"
        again = fit_preprocessor(changed, [0, 1])
        for key in ["player_mean", "player_scale", "state_mean", "state_scale"]:
            np.testing.assert_array_equal(again[key], prep[key])
        self.assertEqual(again["vocabularies"], prep["vocabularies"])
        inputs = transform(self.raw, prep, [2])
        # First primary category is the explicit unknown, not a new fitted word.
        self.assertEqual(inputs["players"][0, 1, len(NUMERIC_FEATURES)], 1.)

    def test_identifiers_names_labels_and_source_order_are_not_player_features(self):
        changed_players = self.players.copy()
        changed_players["steamid"] = [f"new{index}" for index in range(len(changed_players))]
        changed_players["name"] = "newname"
        changed_players["future_winner"] = "T"
        changed_states = self.states.copy()
        changed_states["ct_win"] = 1 - changed_states.ct_win
        result = raw_from_frames(changed_states, changed_players)
        for key in self.raw:
            np.testing.assert_array_equal(result[key], self.raw[key])

    def test_player_attribute_association_is_preserved(self):
        changed = self.players.copy()
        changed.loc[1, "hp"], changed.loc[2, "hp"] = 10, 100
        first = raw_from_frames(self.states, changed)
        changed.loc[1, "hp"], changed.loc[2, "hp"] = 100, 10
        second = raw_from_frames(self.states, changed)
        np.testing.assert_array_equal(first["state"], second["state"])
        np.testing.assert_array_equal(first["player_numeric"].sum(axis=1), second["player_numeric"].sum(axis=1))
        self.assertFalse(np.array_equal(first["player_numeric"], second["player_numeric"]))

    def test_preprocessor_roundtrip_unknown_and_zero_variance(self):
        prep = fit_preprocessor(self.raw, [0])
        self.assertTrue((prep["state_scale"] == 1).all())
        with tempfile.TemporaryDirectory() as temporary:
            save_preprocessor(prep, temporary)
            restored = load_preprocessor(temporary)
            for key, values in transform(self.raw, prep).items():
                np.testing.assert_array_equal(values, transform(self.raw, restored)[key])
            with self.assertRaises(ValueError):
                save_preprocessor(prep, temporary)


class NeuralSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        cls.tf = tf
        states, players = frames()
        cls.raw = raw_from_frames(states, players)
        cls.prep = fit_preprocessor(cls.raw, [0, 1])
        cls.model = make_model(tf, cls.prep["player_width"], seed=42)
        cls.predict = staticmethod(prediction_function(cls.model, tf))

    def test_permutation_invariance_including_cross_side_interleaving(self):
        expected = predict_inputs(transform(self.raw, self.prep), self.predict)
        for permutation in [[9, 0, 8, 1, 7, 2, 6, 3, 5, 4], list(reversed(range(10)))]:
            changed = {key: (value.copy() if key == "state" else value[:, permutation].copy())
                       for key, value in self.raw.items()}
            np.testing.assert_allclose(predict_inputs(transform(changed, self.prep), self.predict),
                                       expected, atol=2e-7, rtol=0)

    def test_dead_players_cannot_contribute_even_with_dense_bias(self):
        inputs = transform(self.raw, self.prep)
        expected = predict_inputs(inputs, self.predict)
        changed = {key: value.copy() for key, value in inputs.items()}
        changed["players"][:, 0] = 12345.
        np.testing.assert_array_equal(predict_inputs(changed, self.predict), expected)
        raw = {key: value.copy() for key, value in self.raw.items()}
        raw["player_numeric"][:, 0] = np.nan
        raw["primary_weapon"][:, 0] = "dead"
        np.testing.assert_array_equal(predict_inputs(transform(raw, self.prep), self.predict), expected)

    def test_builtin_serialization_and_predictor_parity(self):
        expected = predict_inputs(transform(self.raw, self.prep), self.predict)
        with tempfile.TemporaryDirectory() as temporary:
            save_preprocessor(self.prep, temporary)
            self.model.save(Path(temporary) / "model.keras")
            predictor = DeepSetsPredictor(temporary).load()
            np.testing.assert_array_equal(predictor.predict(self.raw), expected)
            self.assertEqual(predictor.model.count_params(), self.model.count_params())

    def test_masked_pooling_is_sum_not_average_over_survivors(self):
        probe = self.tf.keras.Model(self.model.inputs, [self.model.get_layer("shared_player_2").output,
                                                       self.model.get_layer("ct_sum").output,
                                                       self.model.get_layer("t_sum").output])
        inputs = transform(self.raw, self.prep)
        encoded, ct, t = [np.asarray(value) for value in probe(inputs, training=False)]
        np.testing.assert_allclose(ct, (encoded * inputs["ct_mask"]).sum(axis=1), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(t, (encoded * inputs["t_mask"]).sum(axis=1), rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
