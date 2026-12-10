"""Save factual old/new feature comparisons on the two reused monitoring sets."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train_position_model import snapshot_keys_sha256

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / "data/position_dataset_70"
OUT = STAGE / "tactical"
FAMILIES = [("Логрегрессия", "classic", "position_model_metrics.json", "С позициями"),
            ("GRU", "gru", "metrics.json", "События + позиции"),
            ("MLP", "mlp", "metrics.json", "С позициями")]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def draw_pair(axes, rows, caption):
    x = np.arange(len(rows))
    for ax, metric, title in zip(axes, ["accuracy", "brier"], ["Accuracy ↑", "Brier ↓"]):
        maximum = .01
        for delta, key, color, label in [(-.19, "before", "#8497AB", "Прежние 74 признака"),
                                          (.19, "after", "#44B8AE", "+ зоны и C4: 136")]:
            values = [row[key][metric] * (100 if metric == "accuracy" else 1) for row in rows]
            maximum = max(maximum, max(values))
            bars = ax.bar(x + delta, values, width=.36, color=color, label=label)
            ax.bar_label(bars, labels=[f"{v:.2f}%" if metric == "accuracy" else f"{v:.4f}" for v in values], padding=5, fontsize=9)
        ax.set(title=f"{caption}\n{title}", xticks=x, xticklabels=[row["family"] for row in rows],
               ylim=(0, 100 if metric == "accuracy" else maximum * 1.25))
        ax.grid(axis="y", alpha=.15); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper left", fontsize=8)


def main():
    old_states = pd.read_parquet(STAGE / "equipment/position_states.parquet")
    new_states = pd.read_parquet(OUT / "position_states.parquet")
    if snapshot_keys_sha256(old_states) != snapshot_keys_sha256(new_states):
        raise ValueError("Outcomes/anchors changed")
    monitoring = []
    fields = ["algorithm", "accuracy", "brier", "round_weighted_accuracy", "round_weighted_brier", "log_loss", "roc_auc"]
    for label, key, filename, variant in FAMILIES:
        directory = "event_gru" if key == "gru" else key
        before = read(STAGE / "equipment" / directory / filename)["models"][variant]
        after = read(OUT / directory / filename)["models"][variant]
        monitoring.append({"family": label, "key": key, "before": {f: before[f] for f in fields},
                           "after": {f: after[f] for f in fields},
                           "accuracy_change_pp": 100 * (after["accuracy"] - before["accuracy"]),
                           "brier_change": after["brier"] - before["brier"]})
    repeated = read(OUT / "monitoring_evaluation.json")
    reused = []
    for label, key, _, _ in FAMILIES:
        before, after = repeated["models"][f"equipment/{key}"], repeated["models"][f"tactical/{key}"]
        reused.append({"family": label, "key": key, "before": before, "after": after,
                       "accuracy_change_pp": 100 * (after["accuracy"] - before["accuracy"]),
                       "brier_change": after["brier"] - before["brier"],
                       "round_weighted_brier_change": after["round_weighted_brier"] - before["round_weighted_brier"]})
    ablations = read(OUT / "classic/validation_ablations.json")["ablations"]
    ablation_rows = [{"name": name, "features": len(row["features"]), "accuracy": row["accuracy"],
                      "round_weighted_brier": row["round_weighted_brier"]} for name, row in ablations.items()]
    report = {"schema_version": 1, "dataset_demos": 70, "train_demos": 56, "features_before": 74, "features_after": 136,
              "monitoring9": {"demos": 9, "states": 3948, "models": monitoring},
              "reused5": {"demos": 5, "states": 2334, "models": reused},
              "lr_train_cv_ablations": ablation_rows, "fresh_holdout": False,
              "note": "Both sets were inspected previously. Fixed feature geometry and training rules; no monitoring threshold tuning. Partial ablations use train-only grouped CV."}
    (OUT / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    draw_pair(axes[0], monitoring, "Прежние 9 контрольных матчей")
    draw_pair(axes[1], reused, "Дополнительные 5 уже просмотренных матчей")
    fig.suptitle("Зоны Mirage и положение C4: проверка новых признаков", fontsize=16, fontweight="bold")
    fig.text(.5, .025, "Те же 70 демо, 56 обучающих; старые признаки и разбиения сохранены.\n"
             "Обе оценки — повторный мониторинг. Подтверждение на новой независимой проверке ещё потребуется.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .95), h_pad=4)
    fig.savefig(OUT / "comparison.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    values = [row["round_weighted_brier"] for row in ablation_rows]
    bars = ax.bar(["Прежние 74", "+ зоны: 100", "+ C4: 110", "+ оба: 136"], values,
                  color=["#8497AB", "#55BFFF", "#55BFFF", "#44B8AE"], width=.55)
    ax.bar_label(bars, labels=[f"{value:.6f}" for value in values], padding=5)
    ax.set(title="Логистическая регрессия: только обучающие матчи", ylabel="Brier с весами раундов ↓", ylim=(0, max(values) * 1.25))
    ax.grid(axis="y", alpha=.15); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .02, "5 разбиений по целым матчам; совместный финальный набор задан заранее. Частичные наборы на контроле не проверялись.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .05, 1, .98)); fig.savefig(OUT / "lr_ablation.png", dpi=170); plt.close(fig)
    print(json.dumps({"monitoring9": [{"family": row["family"], "accuracy_change_pp": row["accuracy_change_pp"]} for row in monitoring],
                      "reused5": [{"family": row["family"], "accuracy_change_pp": row["accuracy_change_pp"]} for row in reused]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
