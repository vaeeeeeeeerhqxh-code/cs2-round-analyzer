"""Save the 50/70 comparison on identical monitoring and fresh test states."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train_position_model import snapshot_keys_sha256

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/position_dataset_70"
FAMILIES = [("Обычная модель", "classic/position_model_metrics.json", "С позициями", "classic"),
            ("GRU", "event_gru/metrics.json", "События + позиции", "gru"),
            ("MLP", "mlp/metrics.json", "С позициями", "mlp")]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def draw_panel(axes, rows, title):
    x = np.arange(len(rows))
    for axis, metric, caption in zip(axes, ["accuracy", "brier"], ["Accuracy ↑", "Brier ↓"]):
        maximum = .01
        for offset, key, color, label in [(-.19, "before", "#8497AB", "50 демо"), (.19, "after", "#44B8AE", "70 демо")]:
            values = [row[key][metric] * (100 if metric == "accuracy" else 1) for row in rows]
            maximum = max(maximum, max(values))
            bars = axis.bar(x + offset, values, width=.36, color=color, label=label)
            axis.bar_label(bars, labels=[f"{v:.2f}%" if metric == "accuracy" else f"{v:.4f}" for v in values], padding=5, fontsize=9)
        axis.set(title=f"{title}\n{caption}", xticks=x, xticklabels=[row["family"] for row in rows],
                 ylim=(0, 100 if metric == "accuracy" else maximum * 1.25))
        axis.grid(axis="y", alpha=.15); axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper left", fontsize=9)


def main():
    old = pd.read_parquet(ROOT / "data/position_dataset_50/equipment/position_states.parquet")
    new = pd.read_parquet(OUT / "equipment/position_states.parquet")
    old_test, new_test = old[old.split.eq("test")], new[new.split.eq("test")]
    if snapshot_keys_sha256(old_test) != snapshot_keys_sha256(new_test):
        raise ValueError("Monitoring outcomes/ticks changed")
    rows = []
    for family, filename, variant, key in FAMILIES:
        reports = [read(ROOT / f"data/position_dataset_{stage}/equipment" / filename) for stage in [50, 70]]
        for report in reports:
            if report["test_demos"] != 9 or report["test_states"] != 3948:
                raise ValueError("A model was evaluated on different monitoring data")
        before, after = [report["models"][variant] for report in reports]
        fields = ["algorithm", "accuracy", "brier", "round_weighted_accuracy", "round_weighted_brier", "log_loss", "roc_auc"]
        rows.append({"family": family, "key": key, "before": {f: before[f] for f in fields},
                     "after": {f: after[f] for f in fields},
                     "accuracy_change_pp": 100 * (after["accuracy"] - before["accuracy"]),
                     "brier_change": after["brier"] - before["brier"],
                     "train_demos_before": reports[0]["train_demos"], "train_demos_after": reports[1]["train_demos"]})
    fresh = read(OUT / "equipment/holdout_evaluation.json")
    fresh_rows = []
    for family, _, _, key in FAMILIES:
        a, b = fresh["models"][f"50/{key}"], fresh["models"][f"70/{key}"]
        fresh_rows.append({"family": family, "before": a, "after": b,
                           "accuracy_change_pp": 100 * (b["accuracy"] - a["accuracy"]),
                           "brier_change": b["brier"] - a["brier"]})
    report = {"schema_version": 1, "comparison": "identical states, labels and fixed feature/training settings",
              "monitoring": {"demos": 9, "states": 3948, "snapshot_keys_sha256": snapshot_keys_sha256(new_test), "models": rows},
              "fresh_holdout": {"demos": fresh["holdout_demos"], "states": fresh["holdout_states"],
                                  "rounds": fresh["holdout_rounds"], "models": fresh_rows},
              "note": "Monitoring test reused; fresh holdout evaluated only after all models frozen. Only five fresh groups; no guaranteed improvement."}
    (OUT / "model_comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    collection = read(OUT / "collection_summary.json")
    collection.update(status="collected_trained_evaluated", training_performed=True,
                      trained_families=["classic", "gru", "mlp"],
                      monitoring_comparison="model_comparison.json",
                      fresh_evaluation="equipment/holdout_evaluation.json")
    (OUT / "collection_summary.json").write_text(json.dumps(collection, ensure_ascii=False, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    draw_panel(axes[0], rows, "Прежние 9 контрольных матчей")
    draw_panel(axes[1], fresh_rows, f"Новые 5 отложенных матчей · {fresh['holdout_states']:,} состояний")
    fig.suptitle("Добавление матчей: 50 → 70 демо", fontsize=17, fontweight="bold")
    fig.text(.5, .02, "Обучение: 41 → 56 демо; те же 74 признака позиций и снаряжения. GRU дополнительно получает события.\n"
             "Прежние 9 матчей — мониторинг; новые 5 исключены из обучения и выбора всех моделей.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .95), h_pad=4)
    fig.savefig(OUT / "model_comparison.png", dpi=170)
    plt.close(fig)
    print(json.dumps({"monitoring": [{"family": row["family"], "accuracy_change_pp": row["accuracy_change_pp"], "brier_change": row["brier_change"]} for row in rows],
                      "fresh_states": fresh["holdout_states"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
