"""Fast guards for the frozen100-demo protocol; no project fitting is triggered."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from models_100_common import partition_states, choose_default, schema_and_scaler, make_splits


def fixture():
    rows = []
    for demo in range(100):
        if demo < 76:
            split, cohort = "train", "expansion_100_train"
        elif demo < 85:
            split, cohort = "test", "new_holdout"
        elif demo < 90:
            split, cohort = "holdout", "fresh_holdout_70"
        else:
            split, cohort = "holdout", "fresh_holdout_100"
        for tick in [100, 200]:
            rows.append({"demo_sha256": str(demo), "demo_filename": str(demo) + ".dem", "split": split,
                         "cohort": cohort, "ct_win": demo % 2, "tick": tick, "round": 1, "x": demo + tick / 100})
    return pd.DataFrame(rows)


class HundredModelsTests(unittest.TestCase):
    def test_partition_complete_and_fresh_is_separate(self):
        frame = fixture()
        parts = partition_states(frame)
        self.assertEqual({k: v.demo_sha256.nunique() for k, v in parts.items()}, {"train": 76, "control9": 9, "control5": 5, "fresh10": 10})
        self.assertEqual(sum(map(len, parts.values())), len(frame))

    def test_mixed_role_or_duplicate_key_rejected(self):
        frame = fixture()
        frame.loc[0, "split"] = "test"
        with self.assertRaises(ValueError):
            partition_states(frame)
        frame = fixture()
        with self.assertRaises(ValueError):
            partition_states(pd.concat([frame, frame.iloc[:1]], ignore_index=True))

    def test_fresh_cannot_be_assigned_to_training(self):
        frame = fixture()
        frame.loc[frame.cohort.eq("fresh_holdout_100"), "split"] = "train"
        with self.assertRaises(ValueError):
            partition_states(frame)

    def test_identity_aliases_and_round_target_inconsistency_rejected(self):
        frame = fixture()
        frame.loc[0, "demo_filename"] = "alias.dem"
        with self.assertRaises(ValueError):
            partition_states(frame)
        frame = fixture()
        frame.loc[0, "ct_win"] = 1
        with self.assertRaises(ValueError):
            partition_states(frame)

    def test_default_selection_only_takes_train_scores(self):
        scores = {"lr": {"accuracy": .75, "round_weighted_brier": .15},
                  "hgb": {"accuracy": .76, "round_weighted_brier": .16},
                  "mlp": {"accuracy": .75, "round_weighted_brier": .14}}
        self.assertEqual(choose_default(scores), "hgb")
        scores["hgb"]["accuracy"] = .75
        self.assertEqual(choose_default(scores), "mlp")
        scores["lr"]["round_weighted_brier"] = .14
        self.assertEqual(choose_default(scores), "lr")

    def test_group_folds_cover_training_only(self):
        train = partition_states(fixture())["train"]
        seen = np.zeros(len(train), int)
        for fit, val in make_splits(train, ["x"]):
            self.assertFalse(set(train.iloc[fit].demo_sha256) & set(train.iloc[val].demo_sha256))
            seen[val] += 1
        np.testing.assert_array_equal(seen, 1)

    def test_scaler_uses_provided_fit_part_only(self):
        fit = pd.DataFrame({"a": [0., 2.], "b": [3., 3.]})
        with tempfile.TemporaryDirectory() as directory:
            scaled = schema_and_scaler(fit, ["a", "b"], Path(directory))
            np.testing.assert_array_equal(scaled, [[-1., 0.], [1., 0.]])
            with np.load(Path(directory) / "state_scaler.npz") as values:
                np.testing.assert_array_equal(values["mean"], [1., 3.])
                np.testing.assert_array_equal(values["scale"], [1., 1.])


if __name__ == "__main__":
    unittest.main()
