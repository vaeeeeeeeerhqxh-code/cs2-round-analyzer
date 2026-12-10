"""Одинаковые признаки для обучения из .dem и прогноза в интерфейсе."""

from math import hypot


BASE_FEATURES = [
    "elapsed", "bomb_planted", "ct_alive", "t_alive", "ct_hp", "t_hp",
    "ct_equipment", "t_equipment", "ct_defuse_kits",
]
POSITION_FEATURES = [
    f"{side}_{feature}"
    for side in ("ct", "t")
    for feature in ("mean_x", "mean_y", "spread")
] + ["nearest_opponents"] + [
    f"{side}_zone_{zone}" for side in ("ct", "t") for zone in range(9)
]


def frame_features(players, elapsed, bomb_planted):
    """Координаты игроков уже переведены в пиксели радара Mirage (0..1024)."""
    alive = {
        side: [p for p in players if p["side"] == side and p["hp"] > 0]
        for side in ("CT", "T")
    }
    row = {"elapsed": float(elapsed), "bomb_planted": int(bomb_planted)}
    for side, label in (("CT", "ct"), ("T", "t")):
        team = alive[side]
        row[f"{label}_alive"] = len(team)
        row[f"{label}_hp"] = sum(p["hp"] for p in team)
        row[f"{label}_equipment"] = sum(p["equipment_value"] for p in team)
        if side == "CT":
            row["ct_defuse_kits"] = sum(p["defuse_kit"] for p in team)
        mean_x = sum(p["x"] for p in team) / len(team) if team else 512
        mean_y = sum(p["y"] for p in team) / len(team) if team else 512
        row[f"{label}_mean_x"] = mean_x / 1024
        row[f"{label}_mean_y"] = mean_y / 1024
        row[f"{label}_spread"] = (
            sum(hypot(p["x"] - mean_x, p["y"] - mean_y) for p in team)
            / len(team) / 1024 if team else 0
        )
        for zone in range(9):
            row[f"{label}_zone_{zone}"] = sum(
                min(2, max(0, int(p["y"] * 3 / 1024))) * 3
                + min(2, max(0, int(p["x"] * 3 / 1024))) == zone
                for p in team
            )
    distances = [
        hypot(ct["x"] - t["x"], ct["y"] - t["y"])
        for ct in alive["CT"] for t in alive["T"]
    ]
    row["nearest_opponents"] = min(distances) / 1024 if distances else 1.0
    return row
