"""Causal, order-invariant player interactions and past 5/10-second movement.

Radar distances are 2D straight-line distances, NOT visibility, navigation or
guaranteed support. IDs join a player's past/current rows; they are never model
inputs. Current rows must match the requested tick exactly.
"""

import math

from tactical_features import TACTICAL_FEATURES, load_zones, rounded_xy, zone_for_point

SCHEMA_VERSION = 1
RADIUS = 128.0
LAGS_SECONDS = (5, 10)
MAX_HISTORY_STALENESS_SECONDS = 5.0
SIDE_INTERACTIONS = [
    "nearest_enemy_mean", "nearest_ally_mean", "isolated_fraction",
    "near_enemy_count", "near_enemy_hp", "near_enemy_armor", "near_enemy_rifles", "near_enemy_awps",
    "front_hp", "front_armor", "front_awp", "front_rifle", "front_ally_distance",
    "a_hp_near_128", "a_rifles_near_128", "a_awps_near_128",
    "b_hp_near_128", "b_rifles_near_128", "b_awps_near_128",
]
INTERACTION_FEATURES = [f"interaction_{side}_{name}" for side in ("ct", "t") for name in SIDE_INTERACTIONS] + [
    "interaction_c4_kit_distance_known", "interaction_c4_kit_min_distance",
    "interaction_c4_ct_kits_near_128", "interaction_c4_ct_hp_near_128",
    "interaction_c4_t_hp_near_128", "interaction_c4_ct_rifles_near_128",
]
SIDE_MOVEMENT = [
    "matched_fraction", "displacement_mean", "displacement_max", "delta_x_mean", "delta_y_mean",
    "zone_change_fraction", "approach_a_mean", "approach_b_mean", "approach_planted_c4_mean",
    "stationary_fraction",
]
MOVEMENT_FEATURES = [name for lag in LAGS_SECONDS for name in
    [f"movement_{lag}s_history_available", f"movement_{lag}s_actual_seconds"] +
    [f"movement_{lag}s_{side}_{field}" for side in ("ct", "t") for field in SIDE_MOVEMENT]]
INTERACTION_MODEL_FEATURES = TACTICAL_FEATURES + INTERACTION_FEATURES
MOVEMENT_MODEL_FEATURES = INTERACTION_MODEL_FEATURES + MOVEMENT_FEATURES
assert len(INTERACTION_FEATURES) == 44 and len(MOVEMENT_FEATURES) == 44


def _records(rows):
    return rows.to_dict("records") if hasattr(rows, "to_dict") else list(rows)


def _mean(values, default=0.0):
    return math.fsum(values) / len(values) if values else default


def _distance(a, b):
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def _living(rows, tick, *, require_ids=False):
    live, ids = [], set()
    for row in _records(rows):
        if int(row["tick"]) != int(tick):
            raise ValueError("Current player rows must match the query tick exactly")
        hp = float(row["hp"])
        if row["side"] not in {"CT", "T"} or not math.isfinite(hp) or not 0 <= hp <= 100:
            raise ValueError("Invalid player side or HP")
        if hp <= 0:
            continue
        x, y = rounded_xy(row["x"], row["y"])
        if require_ids:
            identity = str(row["steamid"])
            if not identity or identity in ids:
                raise ValueError("A living player needs one unique ID per frame")
            ids.add(identity)
        live.append({**row, "x": x, "y": y, "hp": hp})
    # Sorting uses observed values, never outcome or identity, and gives stable sums.
    return sorted(live, key=lambda p: (p["side"], p["x"], p["y"], p["hp"]))


def _plant(tactical):
    if (tactical.get("c4_planted", 0) and tactical.get("c4_plant_position_known", 0)
            and not tactical.get("c4_conflict", 0)):
        x, y = rounded_xy(float(tactical["c4_plant_x"]) * 1024, float(tactical["c4_plant_y"]) * 1024)
        return {"x": x, "y": y}
    return None


def interaction_frame_features(players, tactical, query_tick, *, zones=None):
    """Link current HP/loadout to nearby enemies/allies, A/B and planted C4.

    `tactical` contains the existing causal C4 features at this exact tick.
    Empty distance sets use 1.0 (=1024 radar pixels), with existing alive/kit/
    C4-known flags distinguishing absence. Front means the player(s) with the
    smallest enemy distance; exact ties are averaged rather than ID-selected.
    """
    zones = zones if zones is not None else load_zones()
    live = _living(players, query_tick)
    features = dict.fromkeys(INTERACTION_FEATURES, 0.0)
    for side in ("CT", "T"):
        prefix = f"interaction_{side.lower()}_"
        team = [p for p in live if p["side"] == side]
        opponents = [p for p in live if p["side"] != side]
        enemy_d = [min((_distance(p, q) for q in opponents), default=1024.0) for p in team]
        ally_d = [min((_distance(p, q) for j, q in enumerate(team) if i != j), default=1024.0)
                  for i, p in enumerate(team)]
        features[prefix + "nearest_enemy_mean"] = _mean(enemy_d, 1024.0) / 1024
        features[prefix + "nearest_ally_mean"] = _mean(ally_d, 1024.0) / 1024
        features[prefix + "isolated_fraction"] = _mean([float(d > RADIUS) for d in ally_d])
        close = [p for p, d in zip(team, enemy_d) if opponents and d <= RADIUS]
        features[prefix + "near_enemy_count"] = len(close)
        for field, source, divisor in [("hp", "hp", 100), ("armor", "armor", 100),
                                        ("rifles", "rifles", 1), ("awps", "awps", 1)]:
            features[prefix + "near_enemy_" + field] = math.fsum(float(p[source]) for p in close) / divisor
        if team and opponents:
            front = [i for i, distance in enumerate(enemy_d) if abs(distance - min(enemy_d)) < 1e-9]
            for field, source, divisor in [("hp", "hp", 100), ("armor", "armor", 100),
                                            ("awp", "awps", 1), ("rifle", "rifles", 1)]:
                features[prefix + "front_" + field] = _mean([float(team[i][source]) for i in front]) / divisor
            features[prefix + "front_ally_distance"] = _mean([ally_d[i] for i in front]) / 1024
        for site in ("a", "b"):
            anchor = dict(zip(("x", "y"), zones["sites"][site]))
            near = [p for p in team if _distance(p, anchor) <= RADIUS]
            for field, divisor in [("hp", 100), ("rifles", 1), ("awps", 1)]:
                features[prefix + f"{site}_{field}_near_128"] = math.fsum(float(p[field]) for p in near) / divisor
    plant = _plant(tactical)
    if plant is not None:
        kits = [p for p in live if p["side"] == "CT" and p["defuse_kit"]]
        features["interaction_c4_kit_distance_known"] = bool(kits)
        features["interaction_c4_kit_min_distance"] = min((_distance(p, plant) for p in kits), default=1024.0) / 1024
        features["interaction_c4_ct_kits_near_128"] = sum(_distance(p, plant) <= RADIUS for p in kits)
        for side in ("CT", "T"):
            near = [p for p in live if p["side"] == side and _distance(p, plant) <= RADIUS]
            features[f"interaction_c4_{side.lower()}_hp_near_128"] = math.fsum(p["hp"] for p in near) / 100
            if side == "CT":
                features["interaction_c4_ct_rifles_near_128"] = math.fsum(float(p["rifles"]) for p in near)
    return _finish(features, INTERACTION_FEATURES)


def movement_frame_features(players, history_players, query_tick, *, demo_sha256, round_number,
                            tactical=None, tick_rate=64.0, zones=None):
    """Past endpoint displacement for survivors matched within the same round.

    For lag5/10 use the latest frame <= query_tick - lag*tick_rate. Reject a
    frame more than5s older than that target; never interpolate/backfill from
    future rows. Availability and actual elapsed seconds are explicit. This
    endpoint displacement is not the full travelled path or instant velocity.
    Positive approach means closer to the fixed anchor. C4 approach compares
    both endpoints to the CURRENT, causally known planted bomb position.
    """
    if not math.isfinite(float(tick_rate)) or tick_rate <= 0:
        raise ValueError("Positive finite tick rate required")
    query_tick = int(query_tick)
    zones = zones if zones is not None else load_zones()
    current = _records(players)
    if any(str(p["demo_sha256"]) != str(demo_sha256) or int(p["round"]) != int(round_number) for p in current):
        raise ValueError("Current players belong to a different demo/round")
    live = _living(current, query_tick, require_ids=True)
    # Filter round and time before inspecting coordinates/HP in ignored rows.
    past = [p for p in _records(history_players) if str(p["demo_sha256"]) == str(demo_sha256)
            and int(p["round"]) == int(round_number) and int(p["tick"]) < query_tick]
    features = dict.fromkeys(MOVEMENT_FEATURES, 0.0)
    plant = _plant(tactical or {})
    for lag in LAGS_SECONDS:
        prefix = f"movement_{lag}s_"
        target_tick = query_tick - lag * float(tick_rate)
        eligible = [int(p["tick"]) for p in past if int(p["tick"]) <= target_tick]
        if not eligible:
            continue
        previous_tick = max(eligible)
        if target_tick - previous_tick > MAX_HISTORY_STALENESS_SECONDS * float(tick_rate):
            continue
        old = _living([p for p in past if int(p["tick"]) == previous_tick], previous_tick, require_ids=True)
        old_by_id = {str(p["steamid"]): p for p in old}
        features[prefix + "history_available"] = 1.0
        features[prefix + "actual_seconds"] = (query_tick - previous_tick) / float(tick_rate)
        for side in ("CT", "T"):
            side_prefix = prefix + side.lower() + "_"
            team = [p for p in live if p["side"] == side]
            pairs = [(p, old_by_id[str(p["steamid"])]) for p in team
                     if str(p["steamid"]) in old_by_id and old_by_id[str(p["steamid"])]["side"] == side]
            features[side_prefix + "matched_fraction"] = len(pairs) / len(team) if team else 0.0
            displacements = [_distance(now, before) for now, before in pairs]
            features[side_prefix + "displacement_mean"] = _mean(displacements) / 1024
            features[side_prefix + "displacement_max"] = max(displacements, default=0.0) / 1024
            for axis in ("x", "y"):
                features[side_prefix + f"delta_{axis}_mean"] = _mean([now[axis] - before[axis] for now, before in pairs]) / 1024
            features[side_prefix + "zone_change_fraction"] = _mean([
                float(zone_for_point(now["x"], now["y"], zones) != zone_for_point(before["x"], before["y"], zones))
                for now, before in pairs])
            features[side_prefix + "stationary_fraction"] = _mean([float(d <= 2.0) for d in displacements])
            anchors = {site: dict(zip(("x", "y"), zones["sites"][site])) for site in ("a", "b")}
            if plant is not None:
                anchors["planted_c4"] = plant
            for name, anchor in anchors.items():
                features[side_prefix + f"approach_{name}_mean"] = _mean([
                    _distance(before, anchor) - _distance(now, anchor) for now, before in pairs]) / 1024
    return _finish(features, MOVEMENT_FEATURES)


def _finish(values, names):
    result = {name: float(values[name]) for name in names}
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("Non-finite interaction/movement predictor")
    return result


def feature_definitions():
    """Readable schema; all thresholds are fixed before fitting any model."""
    return {
        "interaction": {
            "distance": "2D radar pixels /1024; no walls, height, line-of-sight or path distance",
            "hp_armor": "current living-player HP/armor sums or means divided by100",
            "near": "within128 radar pixels; A/B use fixed mirage_zones.json site anchors",
            "front": "living player(s) with minimum enemy distance; exact ties averaged",
            "isolated": "fraction of living players whose closest living teammate is farther than128px; lone player counts as isolated",
            "weapon": "inventory counts linked to those specific current living players",
            "missing_distances": "nearest ally/enemy mean uses1.0 when empty; existing alive counts distinguish absence",
            "c4": "only conflict-free known planted position; kit distance known flag explicit; other C4 fields zero when unavailable",
        },
        "movement": {
            "history": "latest same-demo same-round frame at/before t-lag; at most5s older than target",
            "actual_seconds": "exact tick difference / per-demo tick rate; availability flag off means all lag features zero",
            "matching": "same steamid and side, alive at both endpoints; IDs never enter feature vector",
            "distance": "endpoint displacement and approach in radar pixels /1024, not travelled path or instantaneous speed",
            "delta": "positive x right / positive y down in radar coordinates",
            "zone_change_fraction": "fraction of matched survivors whose fixed approximate2D zone differs",
            "stationary_fraction": "fraction of matched survivors with endpoint displacement <=2 radar pixels",
            "matched_fraction": "matched currently living players / all currently living side players; zero for empty side",
            "approach": "mean(old distance-current distance) to fixed A/B/current planted-C4 anchor; positive means closer",
            "c4": "uses only current causally known planted C4 anchor; zero if unknown/conflict; baseline C4 flags distinguish absence",
        },
    }
