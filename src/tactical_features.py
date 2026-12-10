"""Shared, causal 2D Mirage regions and current/observed C4 features.

Only the new features round radar coordinates to 0.1 pixels. Region occupancy
and straight-line distances are approximate, not navigation or visibility.
"""

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

from equipment_features import ENRICHED_POSITION_FEATURES
from project_paths import ROOT, project_file

DEFAULT_ZONES = project_file(ROOT, "mirage_zones.json")
TACTICAL_SCHEMA_VERSION = 1
ZONE_NAMES = ["a_site", "b_site", "mid", "connector", "window", "short", "market",
              "palace", "b_apps", "t_spawn", "ct_spawn", "a_approach", "other"]
ZONE_FEATURES = [f"{side}_tactical_zone_{zone}" for side in ("ct", "t") for zone in ZONE_NAMES]
C4_FEATURES = [
    "c4_inventory_known", "c4_carried", "c4_dropped_observed", "c4_planted", "c4_unknown", "c4_conflict",
    "c4_carrier_x", "c4_carrier_y", "c4_carrier_hp_fraction", "c4_carrier_dist_a", "c4_carrier_dist_b",
    "c4_carrier_t_near_64", "c4_carrier_t_near_128", "c4_carrier_ct_near_64", "c4_carrier_ct_near_128",
] + [f"c4_carrier_zone_{zone}" for zone in ZONE_NAMES] + [
    "c4_plant_position_known", "c4_plant_x", "c4_plant_y", "c4_seconds_since_plant",
    "c4_drop_position_known", "c4_drop_last_x", "c4_drop_last_y", "c4_seconds_since_drop",
]
TACTICAL_EXTRA_FEATURES = ZONE_FEATURES + C4_FEATURES
TACTICAL_FEATURES = ENRICHED_POSITION_FEATURES + TACTICAL_EXTRA_FEATURES
assert len(ZONE_FEATURES) == 26 and len(C4_FEATURES) == 36 and len(TACTICAL_FEATURES) == 136


class ZoneDefinitions(dict):
    """Validated JSON mapping; compiled polygons are private Python attributes."""


def _validate_zones(value):
    if isinstance(value, ZoneDefinitions):
        return value
    if (value.get("schema_version") != 1 or value.get("map") != "de_mirage"
            or value.get("coordinate_system") != "radar_pixels_1024"
            or value.get("map_asset_version") != 2000950
            or value.get("coordinate_rounding_decimals") != 1):
        raise ValueError("Unsupported Mirage region coordinate/schema contract")
    named = ZONE_NAMES[:-1]
    regions = value.get("zones", [])
    if (len(regions) != len(named) or {region["name"] for region in regions} != set(named)
            or len(value.get("priority", [])) != len(named) or set(value["priority"]) != set(named)):
        raise ValueError("Expected the fixed twelve regions, an explicit priority and implicit other")
    by_name = {}
    for region in regions:
        polygon = [tuple(map(float, point)) for point in region["polygon"]]
        if len(polygon) < 3 or any(len(point) != 2 or not all(map(math.isfinite, point)) for point in polygon):
            raise ValueError("Invalid 2D polygon")
        if any(field in region for field in ("z_min", "z_max")):
            raise ValueError("This experiment uses 2D approximate regions, without height inference")
        by_name[region["name"]] = polygon
    for site in ("a", "b"):
        point = value.get("sites", {}).get(site, [])
        if len(point) != 2 or not all(math.isfinite(float(x)) for x in point):
            raise ValueError("Missing finite A/B radar anchors")
    result = ZoneDefinitions(value)
    result.compiled = [(name, by_name[name]) for name in value["priority"]]
    return result


@lru_cache(maxsize=8)
def _load_zones(path, modified_ns, size):
    del modified_ns, size
    return _validate_zones(json.loads(Path(path).read_text(encoding="utf-8")))


def load_zones(path=None):
    """Read the local JSON only; never downloads or fits region boundaries."""
    path = Path(path or DEFAULT_ZONES).resolve()
    stat = path.stat()
    return _load_zones(str(path), stat.st_mtime_ns, stat.st_size)


def zones_sha256(path=None):
    return hashlib.sha256(Path(path or DEFAULT_ZONES).read_bytes()).hexdigest()


def rounded_xy(x, y):
    x, y = float(x), float(y)
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Non-finite current radar position")
    return round(x, 1), round(y, 1)


def _contains(x, y, polygon):
    inside = False
    for i, (ax, ay) in enumerate(polygon):
        bx, by = polygon[(i + 1) % len(polygon)]
        cross = (x - ax) * (by - ay) - (y - ay) * (bx - ax)
        if (abs(cross) <= 1e-7 and min(ax, bx) - 1e-8 <= x <= max(ax, bx) + 1e-8
                and min(ay, by) - 1e-8 <= y <= max(ay, by) + 1e-8):
            return True  # Shared edges use the documented polygon priority.
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
    return inside


def zone_for_point(x, y, zones=None):
    zones = _validate_zones(zones) if zones is not None else load_zones()
    x, y = rounded_xy(x, y)
    for name, polygon in zones.compiled:
        if _contains(x, y, polygon):
            return name
    return "other"


def _records(value):
    if value is None:
        return []
    return value.to_dict("records") if hasattr(value, "to_dict") else list(value)


def _has_c4(inventory):
    return any(token.strip().lower().removeprefix("weapon_") == "c4"
               for token in str(inventory or "").split(","))


def tactical_frame_analysis(players, elapsed, round_events, query_tick, *, tick_rate=64.0, zones=None):
    """Return predictor features and UI metadata from exact current player rows.

    players: CT/T, hp, radar-pixel x/y, inventory, inventory_known; optional
      steamid/id is UI metadata only. If a player tick is supplied it MUST equal
      query_tick: no nearest/previous/future inventory or coordinate filling.
    round_events: one round's event rows from events.parquet (x/y normalized
      by 1024). Future events are filtered before any event-state processing.
    Metadata coordinates are rounded radar pixels. Feature coordinates and
    distances are divided by 1024; timers are seconds, HP is a fraction of100.
    """
    if not math.isfinite(float(elapsed)) or elapsed < 0 or not math.isfinite(float(tick_rate)) or tick_rate <= 0:
        raise ValueError("Invalid prediction clock")
    query_tick = int(query_tick)
    zones = _validate_zones(zones) if zones is not None else load_zones()
    features = dict.fromkeys(TACTICAL_EXTRA_FEATURES, 0.0)
    live, player_zones = [], []
    for index, original in enumerate(_records(players)):
        if original.get("tick") is not None and int(original["tick"]) != query_tick:
            raise ValueError("Tactical equipment/coordinates must be from the exact query tick")
        side, hp = original.get("side"), float(original["hp"])
        if side not in {"CT", "T"} or not math.isfinite(hp) or not 0 <= hp <= 100:
            raise ValueError("Invalid player side/HP")
        if hp <= 0:
            continue
        x, y = rounded_xy(original["x"], original["y"])
        zone = zone_for_point(x, y, zones)
        player = {**original, "x": x, "y": y, "hp": hp, "_index": index, "_zone": zone}
        live.append(player)
        features[f"{side.lower()}_tactical_zone_{zone}"] += 1
        player_zones.append({"id": original.get("steamid", original.get("id")), "side": side,
                             "alive": True, "zone": zone, "x": x, "y": y})
    carriers = [p for p in live if _has_c4(p.get("inventory"))]
    if len(carriers) > 1 or any(p["side"] != "T" for p in carriers):
        raise ValueError("Conflicting current C4 carriers; cannot select an arbitrary player")
    inventory_known = all(bool(p.get("inventory_known", p.get("inventory") is not None)) for p in live if p["side"] == "T")
    features["c4_inventory_known"] = int(inventory_known)
    prefix = [row for row in _records(round_events) if int(row["tick"]) <= query_tick]
    keys = {(row.get("demo_sha256"), row.get("round")) for row in prefix
            if row.get("demo_sha256") is not None or row.get("round") is not None}
    if len(keys) > 1:
        raise ValueError("Supply events from exactly one round")
    prefix = sorted(enumerate(prefix), key=lambda pair: (int(pair[1]["tick"]), pair[0]))
    plant, dropped, history_conflict = None, None, False
    for _, event in prefix:
        kind = event.get("event_type")
        if kind in {"START", "ROUND_START"}:
            plant, dropped, history_conflict = None, None, False
        elif kind == "BOMB_PLANT":
            plant, dropped = event, None
        elif kind == "BOMB_DROP":
            if plant is not None:
                history_conflict = True
            dropped = event
        elif kind in {"BOMB_PICKUP", "BOMB_BEGIN_PLANT", "BOMB_ABORT_PLANT"}:
            if plant is not None:
                history_conflict = True
            dropped = None  # A previous drop observation is no longer current evidence.
    carrier = carriers[0] if carriers else None
    conflict = history_conflict or (carrier is not None and plant is not None)
    features["c4_carried"] = int(carrier is not None)
    features["c4_planted"] = int(plant is not None)
    features["c4_conflict"] = int(conflict)
    # Current observed inventory invalidates an older dropped-position marker.
    if carrier is not None or plant is not None:
        dropped = None
    features["c4_dropped_observed"] = int(dropped is not None)
    features["c4_unknown"] = int(conflict or not (carrier is not None or plant is not None or dropped is not None))
    c4 = {"status": "conflict" if conflict else "carried" if carrier is not None else "planted" if plant is not None
          else "dropped_observed" if dropped is not None else "unknown",
          "carrier_id": None, "carrier_x": None, "carrier_y": None, "carrier_zone": None, "carrier_hp": None,
          "inventory_complete": bool(inventory_known), "conflict": bool(conflict), "plant": None, "drop_observation": None}
    if carrier is not None:
        x, y = carrier["x"], carrier["y"]
        features.update({"c4_carrier_x": x / 1024, "c4_carrier_y": y / 1024,
                         "c4_carrier_hp_fraction": carrier["hp"] / 100,
                         f"c4_carrier_zone_{carrier['_zone']}": 1})
        for site in ("a", "b"):
            ax, ay = zones["sites"][site]
            features[f"c4_carrier_dist_{site}"] = math.hypot(x - ax, y - ay) / 1024
        for side in ("T", "CT"):
            for radius in (64, 128):
                features[f"c4_carrier_{side.lower()}_near_{radius}"] = sum(
                    p["side"] == side and p["_index"] != carrier["_index"]
                    and math.hypot(p["x"] - x, p["y"] - y) <= radius for p in live)
        c4.update({"carrier_id": carrier.get("steamid", carrier.get("id")), "carrier_x": x, "carrier_y": y,
                   "carrier_zone": carrier["_zone"], "carrier_hp": carrier["hp"]})
    for event, kind, metadata_key in [(plant, "plant", "plant"), (dropped, "drop", "drop_observation")]:
        if event is None:
            continue
        age = (query_tick - int(event["tick"])) / float(tick_rate)
        known = bool(event.get("position_known", 0))
        x, y = rounded_xy(float(event["x"]) * 1024, float(event["y"]) * 1024) if known else (None, None)
        features[f"c4_{kind}_position_known"] = int(known)
        features[f"c4_seconds_since_{kind}"] = age
        if known:
            features[f"c4_{kind}_{'last_' if kind == 'drop' else ''}x"] = x / 1024
            features[f"c4_{kind}_{'last_' if kind == 'drop' else ''}y"] = y / 1024
        c4[metadata_key] = {"position_known": known, "x": x, "y": y, "age_seconds": age, "tick": int(event["tick"])}
        if kind == "drop":
            c4[metadata_key].update({"approximate": True, "position_is_current": False})
    features = {name: float(features[name]) for name in TACTICAL_EXTRA_FEATURES}
    if not all(map(math.isfinite, features.values())):
        raise ValueError("Non-finite tactical predictors")
    return {"features": features, "metadata": {"c4": c4, "player_zones": player_zones}}


def tactical_frame_features(players, elapsed, round_events, query_tick, *, tick_rate=64.0, zones=None):
    return tactical_frame_analysis(players, elapsed, round_events, query_tick, tick_rate=tick_rate, zones=zones)["features"]
