"""Plot the saved before/after tuning scores without fitting or predicting."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/position_dataset_70/tactical/tuning"
FAMILIES = [("classic", "Логистическая регрессия"), ("gru", "GRU"), ("mlp", "MLP")]


def main():
    source = OUT / "monitoring_evaluation.json"
    report = json.loads(source.read_text(encoding="utf-8"))
    if report.get("monitoring_used_for_selection") or not report.get("baseline_predictions_reused"):
        raise ValueError("The comparison must use frozen choices and saved baseline predictions")
    comparisons, choices = {}, {}
    for family, _ in FAMILIES:
        folder = OUT / ("event_gru" if family == "gru" else family)
        selection = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
        choices[family] = {key: selection[key] for key in ["selected_candidate", "selected_parameters", "final_epochs"]}
        choices[family]["train_oof_accuracy"] = selection["validation"]["accuracy"]
        choices[family]["train_oof_round_weighted_brier"] = selection["validation"]["round_weighted_brier"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    x = np.arange(len(FAMILIES))
    for row, (key, title, demos, states) in enumerate([
        ("monitoring9_models", "Контроль: 9 матчей", 9, report["monitoring9_states"]),
        ("models", "Доп. контроль: 5 матчей", 5, report["monitoring_states"]),
    ]):
        models = report[key]
        comparisons[str(demos)] = {"demos": demos, "states": states, "families": {}}
        for family, _ in FAMILIES:
            before, after = models[f"baseline/{family}"], models[f"tuned/{family}"]
            comparisons[str(demos)]["families"][family] = {
                "before": {metric: before[metric] for metric in ["accuracy", "brier", "round_weighted_brier"]},
                "after": {metric: after[metric] for metric in ["accuracy", "brier", "round_weighted_brier"]},
                "accuracy_change_pp": 100 * (after["accuracy"] - before["accuracy"]),
                "brier_change": after["brier"] - before["brier"],
            }
        for col, (metric, scale, axis_title) in enumerate([
            ("accuracy", 100, "Accuracy ↑"), ("brier", 1, "Brier ↓"),
        ]):
            ax = axes[row, col]
            before = [models[f"baseline/{family}"][metric] * scale for family, _ in FAMILIES]
            after = [models[f"tuned/{family}"][metric] * scale for family, _ in FAMILIES]
            for offset, values, color, label in [(-.19, before, "#94A3B8", "До подбора"), (.19, after, "#0284C7", "После подбора")]:
                bars = ax.bar(x + offset, values, .36, color=color, label=label)
                ax.bar_label(bars, labels=[f"{value:.2f}%" if metric == "accuracy" else f"{value:.4f}" for value in values], fontsize=9, padding=4)
            ax.set(title=f"{title} · {axis_title}", xticks=x,
                   xticklabels=[name.replace("Логистическая регрессия", "Лог. регрессия") for _, name in FAMILIES],
                   ylim=(0, 100 if metric == "accuracy" else max(before + after) * 1.22))
            ax.grid(axis="y", alpha=.15)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .94), ncol=2, frameon=False)
    fig.suptitle("Подбор параметров на обучающих матчах", fontsize=17, fontweight="bold")
    fig.text(.5, .025, "Одинаковые 136 признаков, 70 демо и порог 0,5. Параметры выбраны по accuracy в 5 train-CV разбиениях.\n"
             "Оба контрольных набора уже использовались раньше: это повторная оценка, а не новый независимый тест.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .085, 1, .90), h_pad=3)
    fig.savefig(OUT / "comparison.png", dpi=170, facecolor="white")
    plt.close(fig)
    saved = {"schema_version": 1, "source_file": source.relative_to(ROOT).as_posix(),
             "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
             "plan_sha256": report["plan_sha256"], "feature_count": 136, "threshold": .5,
             "selection": "pooled train OOF accuracy@0.5; tied candidates use round-weighted Brier then plan order",
             "old_selection": "round-weighted training OOF Brier", "chosen": choices,
             "comparisons": comparisons, "fresh_holdout": False,
             "limitation": "Both monitoring sets were viewed in previous experiments; accuracy and Brier can move in opposite directions"}
    (OUT / "comparison.json").write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"chosen": choices, "comparisons": comparisons}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
