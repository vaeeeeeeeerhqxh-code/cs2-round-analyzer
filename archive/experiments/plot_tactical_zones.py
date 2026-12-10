"""Inspect the fixed approximate 2D Mirage regions used by tactical features."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch

ROOT = Path(__file__).resolve().parent


def main():
    data = json.loads((ROOT / "mirage_zones.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(plt.imread(ROOT / data["reference_radar"]), extent=(0, 1024, 1024, 0))
    colors = plt.get_cmap("tab20").colors
    handles = []
    for index, name in enumerate(data["priority"]):
        zone = next(item for item in data["zones"] if item["name"] == name)
        color = colors[index]
        ax.add_patch(Polygon(zone["polygon"], closed=True, edgecolor=color, facecolor=color, alpha=.3, linewidth=2))
        x = sum(point[0] for point in zone["polygon"]) / len(zone["polygon"])
        y = sum(point[1] for point in zone["polygon"]) / len(zone["polygon"])
        ax.text(x, y, name, color="white", fontsize=8, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=.2", facecolor="black", alpha=.7, edgecolor="none"))
        handles.append(Patch(facecolor=color, alpha=.5, label=zone["label"]))
    for label, point in data["sites"].items():
        ax.scatter(*point, marker="*", s=130, color="white", edgecolor="black", zorder=5)
    ax.set(xlim=(80, 975), ylim=(915, 125), xlabel="X, пиксели радара", ylabel="Y, пиксели радара")
    ax.legend(handles=handles, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9, frameon=False)
    fig.suptitle("Mirage: фиксированные зоны для нового эксперимента", fontsize=16, fontweight="bold")
    fig.text(.5, .025, "Приближённая 2D-разметка по радару; при пересечении действует приоритет из JSON.\n"
             "Точки вне областей относятся к other. Стены, этажи и видимость не моделируются.", ha="center", fontsize=9)
    fig.tight_layout(rect=(.02, .07, 1, .94))
    out = ROOT / "data/position_dataset_70/tactical/zones_overlay.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
