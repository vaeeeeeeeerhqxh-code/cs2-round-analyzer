"""Фиксированный словарь и белый список полей событий CS2.

Один ряд — одно наблюдавшееся событие. Все координаты нормированы по радару
Mirage (1024 пикселя); (0, 0) при неизвестной позиции сопровождается маской 0.
Слоты 1..5 обозначают CT, 6..10 — T, 0 — неизвестный участник/окружение.
"""

EVENT_SCHEMA_VERSION = 1
MAP_ASSET_VERSION = 2000950

EVENT_TYPES = {
    "PAD": 0, "START": 1, "UNK": 2, "KILL": 3, "DAMAGE": 4,
    "BLIND": 5, "GRENADE_THROW": 6, "SMOKE_START": 7, "FIRE_START": 8,
    "BOMB_DROP": 9, "BOMB_PICKUP": 10, "BOMB_PLANT": 11,
    "BOMB_BEGIN_PLANT": 12, "BOMB_ABORT_PLANT": 13,
}

EVENT_COLUMNS = [
    "demo_filename", "demo_sha256", "split", "cohort", "round", "tick",
    "event_type", "actor_slot", "target_slot", "side", "weapon", "grenade",
    "x", "y", "position_known", "target_x", "target_y",
    "target_position_known", "damage", "headshot", "elapsed",
]
EVENT_DTYPES = {
    **{name: "str" for name in ["demo_filename", "demo_sha256", "split", "cohort",
                                "event_type", "weapon", "grenade"]},
    **{name: "int64" for name in ["round", "tick", "actor_slot", "target_slot", "side",
                                  "position_known", "target_position_known", "headshot"]},
    **{name: "float64" for name in ["x", "y", "target_x", "target_y", "damage", "elapsed"]},
}

# Native weapon_fire includes grenade use; these aliases cover the typed Awpy
# names and raw weapon_* names. Trajectory points never become extra throws.
GRENADE_WEAPONS = {
    "smokegrenade": "smoke", "smoke": "smoke",
    "flashbang": "flash", "flash": "flash",
    "hegrenade": "he", "he": "he",
    "molotov": "molotov", "incgrenade": "incendiary",
    "incendiary": "incendiary", "decoy": "decoy",
}


def normalize_weapon(value):
    return str(value or "").lower().removeprefix("weapon_")
