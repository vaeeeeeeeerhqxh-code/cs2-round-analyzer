import json
import unittest

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from analytics.data import (FRAME, MODELS, PLAYERS, RADAR, ROUND, STATES, ct_probability,
                            dataset_digest, filter_states, join_audit, model_directory,
                            players_for, test_group)
from analytics.maps import COLORS, density_grid, density_image, frame_image
from analytics.metrics import candidates, errors, evaluate, reliability


class CalculationTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"demo_sha256": ["a"] * 3 + ["b"], "round": [1, 1, 1, 1],
                                   "tick": [10, 20, 30, 10], "ct_win": [0, 0, 0, 1],
                                   "p_ct": [0.8, 0.8, 0.5, 0.0]})

    def test_threshold_weights_and_errors(self):
        result = evaluate(self.frame)
        self.assertEqual(result["matrix"].tolist(), [[0, 3], [1, 0]])
        self.assertEqual(result["accuracy"], 0)
        self.assertAlmostEqual(result["brier"], (0.64 + 0.64 + 0.25 + 1) / 4)
        self.assertAlmostEqual(result["round_brier"], ((0.64 + 0.64 + 0.25) / 3 + 1) / 2)
        self.assertEqual(errors(self.frame).index.tolist(), [3, 0])
        self.assertEqual(errors(self.frame, False).index.tolist(), [3, 0, 1, 2])

    def test_empty_single_class_and_bins(self):
        empty = self.frame.iloc[:0]
        self.assertIsNone(evaluate(empty))
        self.assertTrue(errors(empty).empty)
        self.assertEqual(reliability(empty)["count"].sum(), 0)
        one_class = self.frame.iloc[:3].assign(p_ct=[0.0, 0.5, 1.0])
        result = evaluate(one_class)
        self.assertEqual(result["matrix"].tolist(), [[1, 2], [0, 0]])
        self.assertTrue(pd.isna(result["classes"].loc[1, "Recall"]))
        bins = reliability(one_class)
        self.assertEqual(bins.index[bins["count"].eq(1)].tolist(), [0, 5, 9])
        self.assertEqual(bins.loc[9, "mean_p"], 1)
        self.assertEqual(bins.loc[9, "observed"], 0)
        self.assertTrue(errors(one_class.assign(p_ct=0)).empty)

    def test_feature_and_class_order(self):
        class ReverseModel:
            classes_ = np.array([1, 0])

            def predict_proba(self, x):
                assert list(x.columns) == ["tick", "round"]
                return np.tile([0.2, 0.8], (len(x), 1))

        bundle = {"model": ReverseModel(), "features": ["tick", "round"]}
        self.assertEqual(ct_probability(self.frame, bundle).tolist(), [0.2] * 4)
        self.assertTrue(ct_probability(self.frame.iloc[:0], bundle).empty)

    def test_corrupt_join_detects_duplicates_loss_and_orphans(self):
        states = self.frame.iloc[[0, 0, 1]][[*FRAME, "round"]]
        players = pd.DataFrame({"demo_sha256": ["a", "a", "b"], "tick": [10, 10, 10],
                                "round": [1, 2, 1], "steamid": ["x", "x", "y"]})
        audit = join_audit(states, players)
        for item in ("Повторные ключи состояний (лишние строки)", "Повторные записи игрока в кадре",
                     "Кадры без записей игроков", "Кадры игроков без состояния",
                     "Кадры с нарушением состава из десяти игроков", "Кадры с несовпадающим номером раунда"):
            self.assertEqual(audit[item], 1, item)

    def test_map_orientation_and_player_status(self):
        field = pd.DataFrame({"side": ["CT", "CT", "T"], "x": [200, 30, 800],
                              "y": [700, 90, 150], "hp": [50, 0, 100]})
        radar = Image.new("RGB", (1024, 1024), "black")
        grid = density_grid(field, "CT", bins=8)
        self.assertEqual(grid.sum(), 1)
        self.assertEqual(grid[5, 1], 1)
        heat = density_image(radar, grid, "CT", 1)
        self.assertGreater(heat.getpixel((200, 700))[2], 200)
        self.assertEqual(heat.getpixel((700, 200))[:3], (0, 0, 0))
        snapshot = frame_image(radar, field)
        self.assertEqual(snapshot.getpixel((200, 690)), COLORS["CT"])
        self.assertEqual(snapshot.getpixel((17, 77)), COLORS["CT"])
        self.assertEqual(snapshot.getpixel((800, 140)), COLORS["T"])


class CommittedDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states = pd.read_parquet(STATES)
        cls.players = pd.read_parquet(PLAYERS)
        cls.digest = dataset_digest(STATES)
        cls.folder = model_directory(cls.digest)
        cls.report = json.loads((cls.folder / "position_model_metrics.json").read_text(encoding="utf-8"))

    def test_join_and_filters_across_dataset(self):
        states, players = self.states, self.players
        self.assertEqual((len(states), len(players)), (13547, 135470))
        self.assertEqual((states.demo_sha256.nunique(), len(states.drop_duplicates(ROUND))), (32, 743))
        self.assertFalse(any(join_audit(states, players).values()))
        self.assertEqual(len(players_for(states, players)), len(players))
        test = test_group(states, "new_holdout")
        one = filter_states(test, match=test.iloc[0].demo_sha256)
        self.assertEqual(one.demo_sha256.nunique(), 1)
        self.assertLess(len(one), len(test))
        self.assertTrue(filter_states(one, split="train").empty)
        frame = one.iloc[[0]]
        actual = players_for(frame, players)
        expected = players.loc[(players.demo_sha256 == frame.iloc[0].demo_sha256)
                               & (players.tick == frame.iloc[0].tick)]
        self.assertEqual(actual.steamid.nunique(), 10)
        pd.testing.assert_frame_equal(actual[["x", "y", "steamid"]].reset_index(drop=True),
                                      expected[["x", "y", "steamid"]].reset_index(drop=True))
        with Image.open(RADAR) as radar:
            self.assertEqual(radar.size, (1024, 1024))

    def test_live_predictions_against_each_cohort_and_json(self):
        controls = {"Без позиций": (0.7095501183898973, 0.17264126381168057),
                    "С позициями": (0.7150749802683505, 0.17493969635335516)}
        for variant, file in MODELS.items():
            bundle = joblib.load(self.folder / file)
            self.assertEqual(bundle["dataset_sha256"], self.digest)
            scores = self.report["models"][variant]
            for cohort, size in [(None, 3948), ("legacy_pilot", 1414), ("new_holdout", 2534)]:
                with self.subTest(variant=variant, cohort=cohort):
                    group = test_group(self.states, cohort)
                    result = evaluate(group.assign(p_ct=ct_probability(group, bundle)))
                    ref = scores if cohort is None else scores["test_cohorts"][cohort]
                    self.assertEqual(result["matrix"].sum(), size)
                    for key, field in [("accuracy", "accuracy"), ("brier", "brier"),
                                       ("round_brier", "round_weighted_brier")]:
                        self.assertAlmostEqual(result[key], ref[field], delta=1e-9)
                    self.assertTrue(candidates(self.report, cohort)["Состояний"].eq(size).all())
                    if cohort == "new_holdout":
                        self.assertAlmostEqual(result["accuracy"], controls[variant][0], delta=1e-9)
                        self.assertAlmostEqual(result["brier"], controls[variant][1], delta=1e-9)


if __name__ == "__main__":
    unittest.main()
