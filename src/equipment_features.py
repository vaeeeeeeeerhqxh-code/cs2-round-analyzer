"""Current armor, held weapons and utility; shared by training and replay.

Counts describe the complete currently held inventory, not the weapon used in
a future combat event. Grenade quantities use native counters (two flashbangs
can share one inventory item name). Only living players contribute to a side.
"""

from collections import Counter

from position_features import BASE_FEATURES, POSITION_FEATURES

SCHEMA_VERSION = 2
SIDE_FIELDS = [
    "armor", "helmets", "armor_0_24", "armor_25_49", "armor_50_74", "armor_75_100",
    "rifles", "smgs", "awps", "other_snipers", "shotguns", "machineguns", "pistols",
    "tasers", "weapon_unknown", "fire_grenades", "smoke_grenades", "he_grenades",
    "flashbangs", "decoy_grenades",
]
EQUIPMENT_FEATURES = [f"{side}_{name}" for side in ("ct", "t") for name in SIDE_FIELDS]
ENRICHED_BASE_FEATURES = BASE_FEATURES + EQUIPMENT_FEATURES
ENRICHED_POSITION_FEATURES = BASE_FEATURES + POSITION_FEATURES + EQUIPMENT_FEATURES
WEAPON_CLASSES = {
    "rifles": {"ak47", "aug", "famas", "galilar", "m4a1", "m4a1_silencer", "sg556"},
    "smgs": {"bizon", "mac10", "mp5sd", "mp7", "mp9", "p90", "ump45"},
    "awps": {"awp"},
    "other_snipers": {"ssg08", "scar20", "g3sg1"},
    "shotguns": {"nova", "xm1014", "mag7", "sawedoff"},
    "machineguns": {"m249", "negev"},
    "pistols": {"glock", "hkp2000", "usp_silencer", "p250", "elite", "fiveseven",
                "tec9", "cz75a", "deagle", "revolver"},
    "tasers": {"taser", "zeus"},
}
UTILITY_FIELDS = ["fire_grenades", "smoke_grenades", "he_grenades", "flashbangs", "decoy_grenades"]
PLAYER_COUNT_FIELDS = list(WEAPON_CLASSES) + ["weapon_unknown"] + UTILITY_FIELDS
PLAYER_EQUIPMENT_FIELDS = ["armor", "helmet", "primary_weapon", "secondary_weapon", "inventory",
                           "inventory_known", *PLAYER_COUNT_FIELDS]
NON_GUN_ITEMS = {"c4", "smokegrenade", "flashbang", "hegrenade", "molotov", "incgrenade", "incendiary",
                 "decoy", "healthshot", "shield", "fists"}


def normalized_weapon(value):
    return str(value or "").strip().lower().removeprefix("weapon_")


def player_equipment(snapshot):
    """Convert one native Awpy snapshot without reading future events."""
    inventory = snapshot.get("inventory")
    known = inventory is not None
    primary = normalized_weapon(snapshot.get("primary_weapon"))
    secondary = normalized_weapon(snapshot.get("secondary_weapon"))
    # If full inventory was not decoded, retain observed native slots and mark
    # the loadout incomplete instead of interpreting it as no weapon.
    names = str(inventory).split(",") if known else [primary, secondary]
    counts = Counter({name: 0 for name in PLAYER_COUNT_FIELDS})
    if not known:
        counts["weapon_unknown"] = 1
    for item in names:
        name = normalized_weapon(item)
        if not name or name in NON_GUN_ITEMS or "knife" in name or "bayonet" in name:
            continue
        category = next((key for key, members in WEAPON_CLASSES.items() if name in members), "weapon_unknown")
        counts[category] += 1
    result = {"armor": int(snapshot["armor"] or 0), "helmet": bool(snapshot["has_helmet"]),
              "primary_weapon": primary, "secondary_weapon": secondary,
              "inventory": str(inventory or ""), "inventory_known": int(known), **counts}
    for field in UTILITY_FIELDS:
        result[field] = int(snapshot[field] or 0)
    return result


def equipment_frame_features(players):
    """Forty current-inventory features in a stable canonical order."""
    values = {}
    for side, prefix in (("CT", "ct"), ("T", "t")):
        live = [p for p in players if p["side"] == side and p["hp"] > 0]
        values[f"{prefix}_armor"] = sum(p["armor"] for p in live)
        values[f"{prefix}_helmets"] = sum(bool(p["helmet"]) for p in live)
        for low, high in ((0, 24), (25, 49), (50, 74), (75, 100)):
            values[f"{prefix}_armor_{low}_{high}"] = sum(low <= p["armor"] <= high for p in live)
        for field in PLAYER_COUNT_FIELDS:
            values[f"{prefix}_{field}"] = sum(p[field] for p in live)
    return {name: values[name] for name in EQUIPMENT_FEATURES}
