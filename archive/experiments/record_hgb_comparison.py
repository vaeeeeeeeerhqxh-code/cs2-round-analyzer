"""Create a comparison artifact from frozen monitoring scores only."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data/position_dataset_70/tactical/hgb"
MODELS = [("baseline/classic", "LR · прежняя"), ("baseline/gru", "GRU · прежняя"),
          ("baseline/mlp", "MLP · прежняя"), ("tuned/classic", "LR · подбор"),
          ("tuned/gru", "GRU · подбор"), ("tuned/mlp", "MLP · подбор"),
          ("hgb", "HistGradientBoosting")]


def main():
    path = OUT / "monitoring_evaluation.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["monitoring_used_for_selection"] or not report["baseline_predictions_reused"]:
        raise ValueError("Expected frozen train-only choice and reused baseline predictions")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    summary = {}
    for row, (field, title) in enumerate([("monitoring9_models", "9 контрольных матчей"),
                                          ("models", "5 дополнительных контрольных матчей")]):
        models = report[field]
        summary[field] = {key: {metric: models[key][metric] for metric in ["accuracy", "brier", "round_weighted_brier"]}
                          for key, _ in MODELS}
        for col, (metric, scale) in enumerate([("accuracy", 100), ("brier", 1)]):
            ax = axes[row, col]
            values = [models[key][metric] * scale for key, _ in MODELS]
            bars = ax.barh(np.arange(len(MODELS)), values, height=.6,
                           color=["#94A3B8"] * 3 + ["#60A5FA"] * 3 + ["#059669"])
            ax.bar_label(bars, labels=[f"{v:.2f}%" if metric == "accuracy" else f"{v:.4f}" for v in values], padding=4, fontsize=9)
            ax.set(yticks=np.arange(len(MODELS)), yticklabels=[name for _, name in MODELS],
                   title=f"{title}\n{'Accuracy ↑' if metric == 'accuracy' else 'Brier ↓'}",
                   xlim=(0, 100 if metric == "accuracy" else max(values) * 1.22))
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=.15)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("HistGradientBoosting на 136 признаках", fontsize=17, fontweight="bold")
    fig.text(.5, .025, "Все модели используют те же обучающие и контрольные матчи. HGB выбран по пяти разбиениям обучающих матчей.\n"
             "Оба контрольных набора уже использовались; это повторная оценка. Старые модели и результаты сохранены.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .075, 1, .95), h_pad=3)
    fig.savefig(OUT / "comparison.png", dpi=170, facecolor="white")
    plt.close(fig)
    result = {"source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "selection": "training grouped OOF accuracy@0.5", "fresh_holdout": False,
              "models": summary}
    (OUT / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
