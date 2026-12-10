"""Current living-player height descriptors for a separate HGB ablation.

World coordinates retain game units. Horizontal proximity does not establish
visibility, navigation distance or a tactical advantage. Player identities
only validate unique rows; they never select a neighbour or enter predictors.
"""

import math

from tactical_features import TACTICAL_FEATURES

SCHEMA_VERSION = 1
SIDE_HEIGHT_FIELDS = [
    "mean_z", "min_z", "max_z", "std_z", "range_z",
    "nearest_enemy_signed_dz_mean", "nearest_enemy_abs_dz_mean", "nearest_enemy_available",
    "nearest_ally_signed_dz_mean", "nearest_ally_abs_dz_mean", "nearest_ally_available",
]
HEIGHT_FEATURES = [f"height_{side}_{field}" for side in ("ct", "t") for field in SIDE_HEIGHT_FIELDS] + [
    "height_ct_minus_t_mean_z",
]
HEIGHT_MODEL_FEATURES = TACTICAL_FEATURES + HEIGHT_FEATURES
assert len(HEIGHT_FEATURES) == 23 and len(HEIGHT_MODEL_FEATURES) == 159


def _integer(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid {name}") from error
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"Invalid {name}")
    return int(number)


def _mean(values):
    return math.fsum(values) / len(values) if values else 0.0


def _living(players, query_tick, demo_sha256, round_number):
    rows = players.to_dict("records") if hasattr(players, "to_dict") else list(players)
    tick, identities, live = _integer(query_tick, "query tick"), set(), []
    for row in rows:
        if _integer(row.get("tick"), "player tick") != tick:
            raise ValueError("Current player rows must match the query tick exactly")
        if demo_sha256 is not None and row.get("demo_sha256") != demo_sha256:
            raise ValueError("Current player belongs to another demo")
        if round_number is not None and _integer(row.get("round"), "round") != _integer(round_number, "query round"):
            raise ValueError("Current player belongs to another round")
        identity = row.get("steamid")
        if identity is None or (isinstance(identity, float) and not math.isfinite(identity)) or not str(identity).strip():
            raise ValueError("Player requires an identity for duplicate validation")
        identity = str(identity)
        if identity in identities:
            raise ValueError("Duplicate player in current frame")
        identities.add(identity)
        try:
            hp = float(row["hp"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid player HP") from error
        if row.get("side") not in {"CT", "T"} or not math.isfinite(hp) or not 0 <= hp <= 100:
            raise ValueError("Invalid player side or HP")
        if hp == 0:
            continue
        try:
            xyz = [float(row[name]) for name in ("world_x", "world_y", "world_z")]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Missing living-player world coordinates") from error
        if not all(map(math.isfinite, xyz)):
            raise ValueError("Non-finite living-player world coordinates")
        live.append({"side": row["side"], "x": xyz[0], "y": xyz[1], "z": xyz[2]})
    # Observed geometry only; identities and labels cannot affect tie handling.
    return sorted(live, key=lambda p: (p["side"], p["x"], p["y"], p["z"]))


def _nearest_height(player, neighbours):
    distances = [(q["x"] - player["x"]) ** 2 + (q["y"] - player["y"]) ** 2 for q in neighbours]
    nearest = min(distances)
    differences = [player["z"] - q["z"] for q, d in zip(neighbours, distances) if d == nearest]
    return _mean(differences), _mean([abs(value) for value in differences])


def height_frame_features(players, query_tick, *, demo_sha256=None, round_number=None):
    """Return23 fixed height features from the exact current tick.

For each live player, average its z-minus-neighbour-z over every exactly tied
nearest horizontal neighbour, then average those per-player values within the
side. Absolute differences are averaged before the team reduction, never taken
after cancellation. A player's own row is excluded from ally candidates.
Empty sides/pair sets produce zero, with existing alive counts and pair flags
distinguishing absence. The CT-minus-T mean is zero unless both sides exist.
"""
    live = _living(players, query_tick, demo_sha256, round_number)
    features = dict.fromkeys(HEIGHT_FEATURES, 0.0)
    sides = {side: [p for p in live if p["side"] == side] for side in ("CT", "T")}
    for side, team in sides.items():
        prefix = f"height_{side.lower()}_"
        if not team:
            continue
        heights = [p["z"] for p in team]
        mean = _mean(heights)
        features.update({prefix + "mean_z": mean, prefix + "min_z": min(heights),
            prefix + "max_z": max(heights), prefix + "std_z": math.sqrt(_mean([(z - mean) ** 2 for z in heights])),
            prefix + "range_z": max(heights) - min(heights)})
        enemies = sides["T" if side == "CT" else "CT"]
        for kind, available in (("enemy", bool(enemies)), ("ally", len(team) > 1)):
            features[prefix + f"nearest_{kind}_available"] = float(available)
            if not available:
                continue
            per_player = [_nearest_height(p, enemies if kind == "enemy" else [q for j, q in enumerate(team) if j != i])
                          for i, p in enumerate(team)]
            features[prefix + f"nearest_{kind}_signed_dz_mean"] = _mean([value[0] for value in per_player])
            features[prefix + f"nearest_{kind}_abs_dz_mean"] = _mean([value[1] for value in per_player])
    if sides["CT"] and sides["T"]:
        features["height_ct_minus_t_mean_z"] = features["height_ct_mean_z"] - features["height_t_mean_z"]
    result = {name: float(features[name]) for name in HEIGHT_FEATURES}
    if not all(map(math.isfinite, result.values())):
        raise ValueError("Non-finite derived height feature")
    return result


def feature_definitions():
    return {
        "units": "unscaled native world-coordinate game units; no data-fitted preprocessing",
        "population": "only players with current HP>0 at the exact requested demo/round/tick",
        "side_statistics": "mean/min/max/population std(ddof=0)/range of alive-player world_z; zero for empty side",
        "horizontal_nearest": "minimum squared Euclidean distance in world_x/world_y; height does not choose neighbour",
        "ties": "average all exact minimum-distance ties per player, then equally average live players of the side",
        "signed_dz": "current player's world_z minus neighbour's world_z; positive means higher",
        "absolute_dz": "mean of absolute individual height differences, not absolute of mean signed difference",
        "ally": "own row excluded by row position, not identity; co-located distinct players remain eligible",
        "availability": "enemy=side alive and opponent alive; ally=at least two alive on side; otherwise pair values zero",
        "ct_minus_t": "mean CT world_z minus mean T world_z only when both sides alive; otherwise zero",
        "translation": "common vertical translation shifts nonempty side mean/min/max; std/range/pair differences and CT-minus-T stay unchanged",
        "identity": "steamid used only to reject duplicate source players; IDs, labels and outcomes are not predictors",
        "limitations": "height/horizontal proximity alone do not establish floors, line of sight, movement, navigation or tactical advantage",
    }
