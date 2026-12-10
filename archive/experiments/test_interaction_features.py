"""Counterexamples for causality and player-linked feature semantics."""

import unittest

from interaction_features import interaction_frame_features, movement_frame_features, INTERACTION_FEATURES, MOVEMENT_FEATURES


def player(identity="ct", side="CT", tick=640, x=300, y=400, **changes):
    return {"demo_sha256": "demo", "round": 2, "steamid": identity, "side": side, "tick": tick,
            "x": x, "y": y, "hp": 100, "armor": 100, "rifles": 1, "awps": 0,
            "defuse_kit": False, **changes}


def motion(now, history, **changes):
    return movement_frame_features(now, history, 640, demo_sha256="demo", round_number=2, **changes)


class InteractionTests(unittest.TestCase):
    def test_hp_weapon_link_is_preserved_when_team_totals_are_same(self):
        near, far, enemy = player("a", x=300, hp=10, rifles=0, awps=1), player("b", x=600), player("e", "T", x=320)
        first = interaction_frame_features([near, far, enemy], {}, 640)
        second = interaction_frame_features([{**near, "hp": 100, "rifles": 1, "awps": 0},
                                              {**far, "hp": 10, "rifles": 0, "awps": 1}, enemy], {}, 640)
        self.assertNotEqual(first["interaction_ct_front_hp"], second["interaction_ct_front_hp"])
        self.assertNotEqual(first["interaction_ct_near_enemy_awps"], second["interaction_ct_near_enemy_awps"])

    def test_player_order_ties_identity_and_label_do_not_affect_interactions(self):
        rows = [player("a", x=300, hp=20), player("b", x=340, hp=100), player("e", "T", x=320)]
        first = interaction_frame_features(rows, {}, 640)
        self.assertEqual(first["interaction_ct_front_hp"], .6)
        second = interaction_frame_features([{**p, "steamid": str(i), "ct_win": 1} for i, p in enumerate(reversed(rows))], {}, 640)
        self.assertEqual(first, second)

    def test_dead_players_do_not_affect_interactions(self):
        rows = [player(), player("e", "T", x=400)]
        self.assertEqual(interaction_frame_features(rows, {}, 640),
                         interaction_frame_features(rows + [player("dead", x=301, hp=0, awps=99)], {}, 640))

    def test_current_tick_cannot_be_filled(self):
        for tick in (639, 641):
            with self.assertRaises(ValueError):
                interaction_frame_features([player(tick=tick)], {}, 640)

    def test_c4_kit_distance_known_and_unknown(self):
        rows = [player(defuse_kit=True)]
        tactical = {"c4_planted": 1, "c4_plant_position_known": 1, "c4_plant_x": 350 / 1024, "c4_plant_y": 400 / 1024}
        actual = interaction_frame_features(rows, tactical, 640)
        self.assertEqual(actual["interaction_c4_kit_distance_known"], 1)
        self.assertEqual(actual["interaction_c4_kit_min_distance"], 50 / 1024)
        for unavailable in ({}, {**tactical, "c4_conflict": 1}, {**tactical, "c4_plant_position_known": 0}):
            result = interaction_frame_features(rows, unavailable, 640)
            self.assertEqual(result["interaction_c4_kit_distance_known"], 0)
            self.assertEqual(result["interaction_c4_ct_hp_near_128"], 0)

    def test_schema(self):
        self.assertEqual(list(interaction_frame_features([], {}, 640)), INTERACTION_FEATURES)
        self.assertEqual(list(motion([], [])), MOVEMENT_FEATURES)

    def test_exact_5_10_seconds_known_displacement(self):
        now = [player(x=400)]
        result = motion(now, [player(tick=0, x=200), player(tick=320, x=300)])
        self.assertEqual(result["movement_5s_actual_seconds"], 5)
        self.assertEqual(result["movement_10s_actual_seconds"], 10)
        self.assertEqual(result["movement_5s_ct_displacement_mean"], 100 / 1024)
        self.assertEqual(result["movement_10s_ct_displacement_mean"], 200 / 1024)

    def test_future_other_round_and_other_demo_ignored_before_coordinates(self):
        now, old = [player()], [player(tick=320, x=200)]
        ignored = [player(tick=641, x=float("nan")), player(tick=320, round=1, x=float("nan")),
                   player(tick=320, demo_sha256="another", x=float("nan"))]
        self.assertEqual(motion(now, old), motion(now, old + ignored))

    def test_no_future_nearest_fill_or_too_old_history(self):
        for history in ([player(tick=321)], [player(tick=-1)], []):
            result = motion([player()], history)
            self.assertEqual(result["movement_5s_history_available"], 0)
        result = motion([player()], [player(tick=0)])
        self.assertEqual(result["movement_5s_history_available"], 1)
        self.assertEqual(result["movement_5s_actual_seconds"], 10)

    def test_after_lag_target_is_ignored_before_bad_coordinates(self):
        now, old = [player()], [player(tick=320, x=200)]
        self.assertEqual(motion(now, old), motion(now, old + [player(tick=321, x=float("nan"))]))

    def test_tick_rate_controls_actual_history_clock(self):
        result = motion([player(x=400)], [player(tick=480, x=300), player(tick=320, x=200)], tick_rate=32)
        self.assertEqual(result["movement_5s_actual_seconds"], 5)
        self.assertEqual(result["movement_10s_actual_seconds"], 10)
        self.assertEqual(result["movement_5s_ct_displacement_mean"], 100 / 1024)
        self.assertEqual(result["movement_10s_ct_displacement_mean"], 200 / 1024)

    def test_consistent_id_renaming_leaves_movement_unchanged(self):
        now, old = [player("one", x=400), player("two", x=500)], [player("one", tick=320, x=300), player("two", tick=320, x=450)]
        rename = lambda rows: [{**p, "steamid": "renamed_" + p["steamid"], "ct_win": 0} for p in rows]
        self.assertEqual(motion(now, old), motion(rename(now), rename(old)))

    def test_no_dead_or_unmatched_or_changed_side_displacements(self):
        now = [player("live", x=400), player("dead", x=999, hp=0), player("new", x=400)]
        old = [player("live", tick=320, x=300), player("dead", tick=320, x=0), player("new", tick=320, hp=0)]
        result = motion(now, old)
        self.assertEqual(result["movement_5s_ct_matched_fraction"], .5)
        self.assertEqual(result["movement_5s_ct_displacement_mean"], 100 / 1024)
        result = motion([player()], [player(tick=320, side="T")])
        self.assertEqual(result["movement_5s_ct_matched_fraction"], 0)

    def test_round_boundary_and_order_invariance(self):
        now = [player("a", x=400), player("b", x=500)]
        old = [player("a", tick=320, x=300), player("b", tick=320, x=450)]
        self.assertEqual(motion(now, old), motion(list(reversed(now)), list(reversed(old))))
        self.assertEqual(motion(now, [{**p, "round": 1} for p in old])["movement_5s_history_available"], 0)
        with self.assertRaises(ValueError):
            motion([{**now[0], "round": 1}], old)

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            motion([player(), player(x=310)], [])

    def test_planted_c4_approach_uses_current_known_anchor(self):
        result = motion([player(x=400)], [player(tick=320, x=300)], tactical={"c4_planted": 1,
            "c4_plant_position_known": 1, "c4_plant_x": 450 / 1024, "c4_plant_y": 400 / 1024})
        self.assertEqual(result["movement_5s_ct_approach_planted_c4_mean"], 100 / 1024)


if __name__ == "__main__":
    unittest.main()
