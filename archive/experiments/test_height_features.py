"""Meaningful geometry/causality checks for the fixed23 height descriptors."""

import itertools
import math
import unittest

from height_features import HEIGHT_FEATURES, HEIGHT_MODEL_FEATURES, height_frame_features


def player(identity, side, x, y, z, hp=100, tick=100):
    return {"steamid": str(identity), "side": side, "world_x": x, "world_y": y,
            "world_z": z, "hp": hp, "tick": tick, "demo_sha256": "example", "round": 2}


def calculate(rows):
    return height_frame_features(rows, 100, demo_sha256="example", round_number=2)


class HeightFeatures(unittest.TestCase):
    def test_geometry_population_std_and_direction(self):
        # Nearest neighbours are chosen horizontally: CT1 must choose T3 despite
        # its much larger vertical separation, not the farther same-height T4.
        rows = [player(1, "CT", 0, 0, 100), player(2, "CT", 10, 0, 200),
                player(3, "T", 1, 0, 1000), player(4, "T", 20, 0, 100)]
        f = calculate(rows)
        self.assertEqual(list(f), HEIGHT_FEATURES)
        self.assertEqual(len(HEIGHT_MODEL_FEATURES), 159)
        self.assertEqual(f["height_ct_mean_z"], 150)
        self.assertEqual(f["height_ct_min_z"], 100)
        self.assertEqual(f["height_ct_max_z"], 200)
        self.assertEqual(f["height_ct_std_z"], 50)
        self.assertEqual(f["height_ct_range_z"], 100)
        self.assertEqual(f["height_ct_nearest_enemy_signed_dz_mean"], -850)
        self.assertEqual(f["height_ct_nearest_enemy_abs_dz_mean"], 850)
        self.assertEqual(f["height_ct_nearest_ally_signed_dz_mean"], 0)
        self.assertEqual(f["height_ct_nearest_ally_abs_dz_mean"], 100)
        self.assertEqual(f["height_ct_minus_t_mean_z"], -400)
        self.assertTrue(all(math.isfinite(value) for value in f.values()))

    def test_nearest_enemy_ties_average_signed_and_absolute_before_reduction(self):
        rows = [player(1, "CT", 0, 0, 100), player(2, "T", -1, 0, 0),
                player(3, "T", 1, 0, 200)]
        f = calculate(rows)
        self.assertEqual(f["height_ct_nearest_enemy_signed_dz_mean"], 0)
        self.assertEqual(f["height_ct_nearest_enemy_abs_dz_mean"], 100)
        self.assertEqual(f["height_t_nearest_enemy_signed_dz_mean"], 0)
        self.assertEqual(f["height_t_nearest_enemy_abs_dz_mean"], 100)

    def test_nearest_ally_ties_and_colocated_distinct_players(self):
        rows = [player(1, "CT", 0, 0, 100), player(2, "CT", -1, 0, 0),
                player(3, "CT", 1, 0, 300)]
        f = calculate(rows)
        self.assertAlmostEqual(f["height_ct_nearest_ally_signed_dz_mean"], (-50 - 100 + 200) / 3)
        self.assertEqual(f["height_ct_nearest_ally_abs_dz_mean"], 150)
        colocated = calculate([player(1, "CT", 0, 0, 10), player(2, "CT", 0, 0, 30)])
        self.assertEqual(colocated["height_ct_nearest_ally_abs_dz_mean"], 20)
        self.assertEqual(colocated["height_ct_nearest_ally_available"], 1)

    def test_player_order_and_identity_label_fields_do_not_change_features(self):
        rows = [player(1, "CT", 0, 0, 100), player(2, "CT", 10, 0, 200),
                player(3, "T", 1, 0, 1000), player(4, "T", 20, 0, 100)]
        expected = calculate(rows)
        for order in itertools.permutations(rows):
            self.assertEqual(calculate(order), expected)
        changed = [{**row, "steamid": str(9000 + i), "ct_win": i % 2, "name": "ignored",
                    "future_winner": "T", "yaw": 180} for i, row in enumerate(rows)]
        self.assertEqual(calculate(changed), expected)

    def test_vertical_translation_and_horizontal_translation_rotation(self):
        rows = [player(1, "CT", 0, 0, 10), player(2, "CT", 10, 0, 30),
                player(3, "T", 0, 1, 50), player(4, "T", 20, 0, 20)]
        before = calculate(rows)
        shifted = calculate([{**row, "world_z": row["world_z"] + 125} for row in rows])
        for name in HEIGHT_FEATURES:
            offset = 125 if name.endswith(("_mean_z", "_min_z", "_max_z")) and name != "height_ct_minus_t_mean_z" else 0
            self.assertAlmostEqual(shifted[name], before[name] + offset, msg=name)
        rotated = [{**row, "world_x": -row["world_y"] + 500, "world_y": row["world_x"] - 200} for row in rows]
        self.assertEqual(calculate(rotated), before)

    def test_dead_players_are_ignored_and_empty_sets_are_explicit(self):
        row = player(1, "CT", 0, 0, -100)
        dead = player(2, "T", float("nan"), float("inf"), 999999, hp=0)
        self.assertEqual(calculate([row, dead]), calculate([row]))
        f = calculate([row])
        self.assertEqual(f["height_ct_mean_z"], -100)
        self.assertEqual(f["height_ct_std_z"], 0)
        self.assertEqual(f["height_ct_minus_t_mean_z"], 0)
        self.assertTrue(all(value == 0 for name, value in f.items() if name.startswith("height_t_")))
        self.assertTrue(all(value == 0 for name, value in f.items() if "nearest_" in name))
        self.assertTrue(all(value == 0 for value in calculate([]).values()))
        self.assertTrue(all(value == 0 for value in calculate([dead]).values()))
        pair = calculate([row, player(3, "T", 1, 0, -100)])
        self.assertEqual(pair["height_ct_nearest_enemy_available"], 1)
        self.assertEqual(pair["height_ct_nearest_enemy_abs_dz_mean"], 0)

    def test_wrong_ticks_demo_round_and_duplicate_players_are_rejected(self):
        row = player(1, "CT", 0, 0, 10)
        for changes in ({"tick": 99}, {"tick": 101}, {"tick": 100.1},
                        {"demo_sha256": "different"}, {"round": 3}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                calculate([{**row, **changes}])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            calculate([row, dict(row)])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            calculate([row, {**row, "hp": 0}])
        with self.assertRaises(ValueError):
            calculate([{**row, "hp": 0, "tick": 101}])

    def test_bad_live_coordinates_hp_side_or_identity_are_rejected(self):
        row = player(1, "CT", 0, 0, 10)
        for changes in ({"world_z": float("nan")}, {"world_x": float("inf")},
                        {"hp": -1}, {"hp": 101}, {"hp": float("nan")},
                        {"side": "spectator"}, {"steamid": None}, {"steamid": ""}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                calculate([{**row, **changes}])


if __name__ == "__main__":
    unittest.main()
