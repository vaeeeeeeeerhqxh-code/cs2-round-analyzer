"""Сохранить историю фактических результатов, отдельно от общей проверки.

Первый результат 69,1% взят из оригинального отчёта пилота, без пересчёта.
Запуск: python src/record_experiment_history.py.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from project_paths import ROOT, project_file

REPORT = project_file(ROOT, "experiment_history.json")
ORIGINAL = ROOT / "data" / "history" / "position_metrics_8demos.json"
CURRENT = project_file(ROOT, "position_model_metrics.json")


def run_identity(run):
    keys = ("dataset_demos", "train_demos", "test_demos", "train_states", "test_states",
            "algorithm", "accuracy", "brier", "dataset_sha256")
    values = {key: run[key] for key in keys}
    # Additive HGB variants share a parquet and may tie exactly on monitoring.
    # Preserve both experiment identities without changing historical IDs.
    if run.get("feature_set") in {"interactions", "motion", "height", "deep_sets"}:
        values["feature_set"] = run["feature_set"]
    if run.get("tuning"):
        values.update(tuning=True, selected_candidate=run.get("selected_candidate"))
    return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def make_run(path, label, accuracy_digits, brier_digits, commit=None, include_source_hash=False,
             variant="С позициями"):
    raw = path.read_bytes()
    report = json.loads(raw)
    result = report["models"][variant]
    run = {
        "label": label,
        "dataset_demos": report.get("dataset_demos", report["train_demos"] + report["test_demos"] + report.get("holdout_demos", 0)),
        "train_demos": report["train_demos"], "test_demos": report["test_demos"],
        "train_states": report["train_states"], "test_states": report["test_states"],
        "algorithm": result["algorithm"], "accuracy": result["accuracy"], "brier": result["brier"],
        "accuracy_digits": accuracy_digits, "brier_digits": brier_digits,
        "source_file": path.relative_to(ROOT).as_posix(), "source_commit": commit,
        "dataset_sha256": report.get("dataset_sha256"),
    }
    if include_source_hash:
        run["source_sha256"] = hashlib.sha256(raw).hexdigest()
    if variant != "С позициями":
        run["variant"] = variant
    if report.get("feature_set", "original") != "original":
        run["feature_set"] = report["feature_set"]
    if report.get("holdout_demos", 0):
        run["holdout_demos"] = report["holdout_demos"]
    if report.get("holdout_reused"):
        run["holdout_reused"] = True
    if report.get("tuning") or report.get("experiment") == "tuned":
        run.update(tuning=True, selected_candidate=report.get("selected_candidate"),
                   selected_parameters=report.get("selected_parameters", {}))
    run["id"] = run_identity(run)
    return run


def exact_source_commit(path):
    """Указывать коммит только если он действительно содержит эти байты отчёта."""
    relative = path.relative_to(ROOT).as_posix()
    try:
        commit = subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", relative], cwd=ROOT, text=True,
        ).strip()
        if not commit:
            return None
        committed = subprocess.check_output(["git", "show", f"{commit}:{relative}"], cwd=ROOT)
        return commit if committed == path.read_bytes() else None
    except (OSError, subprocess.CalledProcessError):
        return None


def plot_history(report):
    runs = report["runs"]
    if len(runs) > 13:
        return plot_long_history(report)
    labels = [f"{'GRU' if 'GRU' in r['algorithm'] else 'MLP' if 'MLP' in r['algorithm'] else 'Этап'} {i + 1}: {r['dataset_demos']} демо\n"
              + ("Зоны + C4\n" if r.get("feature_set") == "tactical" else
                 "Снаряжение\n" if r.get("feature_set") == "equipment" else "")
              + f"Контроль: {r['test_demos']}"
              + ((f"\nДоп. контроль: {r['holdout_demos']}" if r.get("holdout_reused") else
                  f"\nНовый тест: {r['holdout_demos']}") if r.get("holdout_demos") else "")
              for i, r in enumerate(runs)]
    colors = ["#9AA8B6"] * (len(runs) - 1) + ["#336B87"]
    reserved = any(run.get("holdout_demos") for run in runs)
    fig, axes = plt.subplots(1, 2, figsize=(max(11, 3.4 * len(runs)), 6 if reserved else 5))
    fig.suptitle("История результатов проекта", fontsize=17, fontweight="bold", y=.98)
    fig.text(.5, .88, "Сохранены исходные результаты каждого этапа · сравнение подходов", ha="center", fontsize=10)
    for ax, field, title in zip(axes, ("accuracy", "brier"), ("Accuracy ↑", "Brier ↓")):
        values = [100 * r[field] if field == "accuracy" else r[field] for r in runs]
        texts = [f"{value:.{r['accuracy_digits']}f}%" if field == "accuracy"
                 else f"{value:.{r['brier_digits']}f}" for r, value in zip(runs, values)]
        bars = ax.bar(labels, values, color=colors, width=.5)
        ax.bar_label(bars, labels=texts, padding=5, fontsize=12)
        ax.set(title=title, ylabel="Верных прогнозов, %" if field == "accuracy" else "Ошибка вероятностей")
        ax.set_ylim(0, 100 if field == "accuracy" else max(values) * 1.3)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .035, "Проверочные выборки и подготовка данных различаются. Это история запусков;\n"
             "влияние расширения отдельно проверяется на одинаковых контрольных матчах.",
             ha="center", fontsize=9, color="#52606D")
    fig.tight_layout(rect=(0, .18 if reserved else .12, 1, .84))
    fig.savefig(project_file(ROOT, "experiment_history.png"), dpi=170, facecolor="white")
    plt.close(fig)


def plot_long_history(report):
    """Keep the expanded history legible without a very wide chart."""
    runs = report["runs"]
    labels = []
    for i, run in enumerate(runs, 1):
        algorithm = "Deep Sets" if "Deep Sets" in run["algorithm"] else "HGB" if "HistGradientBoosting" in run["algorithm"] else "GRU" if "GRU" in run["algorithm"] else "MLP" if "MLP" in run["algorithm"] else "LR"
        feature_set = run.get("feature_set")
        variant = ("Регуляризация HGB" if (run.get("selected_candidate") or "").startswith(("r_", "reg_")) else
                   "Данные каждого игрока" if feature_set == "deep_sets" else
                   "Высота игроков" if feature_set == "height" else
                   "Взаимодействия + движение 5–10 с" if feature_set == "motion" else
                   "Взаимодействия игроков" if feature_set == "interactions" else
                   "Зоны + C4: тюнинг" if run.get("tuning") else
                   "Зоны + C4" if feature_set == "tactical" else
                   "Снаряжение" if feature_set == "equipment" else "Исходные признаки")
        labels.append(f"{i}. {algorithm} · {run['dataset_demos']} демо\n{variant}")
    fig, axes = plt.subplots(1, 2, figsize=(14, max(7, .52 * len(runs) + 2)), sharey=True)
    colors = ["#9AA8B6"] * (len(runs) - 1) + ["#336B87"]
    y = list(range(len(runs)))
    for ax, field, title in zip(axes, ["accuracy", "brier"], ["Accuracy ↑", "Brier ↓"]):
        values = [run[field] * (100 if field == "accuracy" else 1) for run in runs]
        bars = ax.barh(y, values, color=colors, height=.6)
        ax.bar_label(bars, labels=[f"{v:.{run['accuracy_digits']}f}%" if field == "accuracy" else f"{v:.{run['brier_digits']}f}"
                                  for run, v in zip(runs, values)], padding=4, fontsize=9)
        ax.set(title=title, xlim=(0, 100 if field == "accuracy" else max(values) * 1.2), yticks=y, yticklabels=labels)
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(axis="x", alpha=.15); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("История результатов проекта", fontsize=17, fontweight="bold")
    fig.text(.5, .025, "Все прежние результаты сохранены; размеры проверок и критерии выбора между этапами различаются.\n"
             "Настройка параметров выполняется только на обучающих матчах. Точные условия — в таблице запусков.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .96))
    fig.savefig(project_file(ROOT, "experiment_history.png"), dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=CURRENT)
    parser.add_argument("--label", default="После расширения")
    parser.add_argument("--variant", default="С позициями",
                        help="Ключ модели в models полного отчёта")
    args = parser.parse_args()
    metrics_path = args.metrics.resolve()
    if not metrics_path.is_relative_to(ROOT):
        parser.error("Отчёт должен находиться в папке проекта")
    original = make_run(ORIGINAL, "Первый пилот", 1, 3, "2176db8")
    if REPORT.exists():
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        for run in report["runs"]:
            if run.get("id") != run_identity(run):
                raise ValueError("Идентификатор сохранённого запуска не совпадает с его результатом")
        if report["runs"][0] != original:
            raise ValueError("Архив первого результата изменился")
    else:
        report = {"schema_version": 1, "comparison_type": "historical runs with different evaluations",
                  "note": "Original published metrics; changes in test sets, preprocessing and weights prevent causal attribution to dataset size.",
                  "runs": [original]}
    current = make_run(metrics_path, args.label, 2, 4,
                       exact_source_commit(metrics_path), include_source_hash=True,
                       variant=args.variant)
    if current["id"] not in {run["id"] for run in report["runs"]}:
        report["runs"].append(current)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_history(report)
    print("Historical runs:", len(report["runs"]))


if __name__ == "__main__":
    main()
