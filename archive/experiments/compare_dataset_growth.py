"""Сравнить реальные этапы расширения на одной фиксированной проверке.

Запуск: python compare_dataset_growth.py. Обученные модели приложения не меняет.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from position_features import BASE_FEATURES, POSITION_FEATURES
from train_position_model import evaluate, fit_weighted, model_candidates, round_weights

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "dataset_progress.json"
FEATURES = BASE_FEATURES + POSITION_FEATURES
ALGORITHM = "Логистическая регрессия"


def fingerprint(frame):
    """Отпечаток наблюдений не зависит от порядка строк в Parquet."""
    columns = ["demo_sha256", "round", "tick", "ct_win", *FEATURES]
    ordered = frame[columns].sort_values(["demo_sha256", "tick"]).reset_index(drop=True)
    for name in FEATURES:
        ordered[name] = ordered[name].astype("float64")
    for name in ("round", "tick", "ct_win"):
        ordered[name] = ordered[name].astype("int64")
    return hashlib.sha256(pd.util.hash_pandas_object(ordered, index=False).to_numpy().tobytes()).hexdigest()


def make_stage(train, test, template, label, dataset_demos):
    train_ids = sorted(train.demo_sha256.unique())
    if set(train_ids) & set(test.demo_sha256):
        raise ValueError("Обучающая демка попала в общую проверку")
    model = fit_weighted(clone(template), train[FEATURES], train.ct_win, round_weights(train))
    probability = model.predict_proba(test[FEATURES])[:, list(model.classes_).index(1)]
    train_fingerprint = fingerprint(train)
    return {
        "id": train_fingerprint[:16], "label": f"{label}: {dataset_demos} демо",
        "dataset_demos": int(dataset_demos), "train_demos": len(train_ids),
        "train_rounds": len(train[["demo_sha256", "round"]].drop_duplicates()),
        "train_states": len(train), "train_demo_sha256": train_ids,
        "train_fingerprint": train_fingerprint,
        "metrics": evaluate(test.ct_win, probability, round_weights(test)),
    }


def save_plot(report):
    stages = report["stages"]
    labels = [f"Набор: {s['dataset_demos']} демо\nОбучение: {s['train_demos']}" for s in stages]
    colors = ["#9AA8B6"] * (len(stages) - 1) + ["#336B87"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle("Прогресс после расширения датасета", fontsize=16, fontweight="bold", y=.98)
    benchmark = report["protocol"]["benchmark"]
    fig.text(.5, .89, f"Одинаковая модель с позициями · проверка на {benchmark['demos']} матчах / "
             f"{benchmark['states']:,} состояниях".replace(",", " "), ha="center", fontsize=10)
    panels = [
        ("Обучающие матчи", [s["train_demos"] for s in stages], "Количество", "int"),
        ("Accuracy ↑", [100 * s["metrics"]["accuracy"] for s in stages], "% состояний", "percent"),
        ("Brier ↓", [s["metrics"]["brier"] for s in stages], "Ошибка вероятностей", "brier"),
    ]
    for ax, (title, values, ylabel, kind) in zip(axes, panels):
        bars = ax.bar(labels, values, color=colors, width=.55)
        text = [f"{v:.2f}%" if kind == "percent" else f"{v:.4f}" if kind == "brier" else str(v) for v in values]
        ax.bar_label(bars, labels=text, padding=5, fontsize=11)
        ax.set(title=title, ylabel=ylabel)
        ax.set_ylim(0, 100 if kind == "percent" else max(values) * 1.3)
        ax.grid(axis="y", alpha=.16)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .035, "Ретроспективное сравнение: одинаковые признаки, обработка и параметры. "
             "Показаны только измеренные этапы.\nAccuracy — обычная доля верных прогнозов; Brier — обычная ошибка вероятностей.",
             ha="center", fontsize=9, color="#52606D")
    fig.tight_layout(rect=(0, .12, 1, .85))
    fig.savefig(ROOT / "dataset_progress.png", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "position_dataset_50" / "position_states.parquet")
    args = parser.parse_args()
    data_path = args.data.resolve()
    df = pd.read_parquet(data_path)
    train = df[df.split == "train"].copy()
    legacy = train[train.cohort == "legacy_pilot"].copy()
    if legacy.empty or train.demo_sha256.nunique() <= legacy.demo_sha256.nunique():
        raise ValueError("Для сравнения нужны исходные и дополнительные обучающие матчи")
    if not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Обнаружены отсутствующие или бесконечные признаки")
    if df.duplicated(["demo_sha256", "tick"]).any():
        raise ValueError("Повторяющиеся состояния")
    if (df.groupby("demo_sha256").split.nunique() != 1).any():
        raise ValueError("Одна демка встречается в нескольких разделениях")
    template = model_candidates()[ALGORITHM]
    settings = {
        "algorithm": ALGORITHM, "features": FEATURES, "sklearn_version": sklearn.__version__,
        "classifier_parameters": template.named_steps["classifier"].get_params(),
        "preprocessing": "median imputation, StandardScaler; fitted separately on each training stage",
        "training_weights": "equal total weight per round", "threshold": .5,
        "comparison_type": "retrospective controlled reconstruction, not original pilot metrics",
    }
    if REPORT.exists():
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        saved_settings = {key: value for key, value in report["protocol"].items() if key != "benchmark"}
        if saved_settings != settings:
            raise ValueError("Параметры эксперимента изменились: нужна отдельная серия сравнений")
        benchmark_ids = report["protocol"]["benchmark"]["demo_sha256"]
        test = df[df.demo_sha256.isin(benchmark_ids)].copy()
        if not test.split.eq("test").all() or fingerprint(test) != report["protocol"]["benchmark"]["fingerprint"]:
            raise ValueError("Общая проверка изменилась: история должна использовать те же наблюдения")
        for stage in report["stages"]:
            historical = train[train.demo_sha256.isin(stage["train_demo_sha256"])]
            if fingerprint(historical) != stage["train_fingerprint"]:
                raise ValueError("Историческая обучающая часть изменилась")
    else:
        test = df[(df.split == "test") & (df.cohort == "new_holdout")].copy()
        if test.empty:
            raise ValueError("Нет новых отложенных матчей для общей проверки")
        benchmark = {
            "demo_sha256": sorted(test.demo_sha256.unique()), "demos": int(test.demo_sha256.nunique()),
            "rounds": len(test[["demo_sha256", "round"]].drop_duplicates()),
            "states": len(test), "fingerprint": fingerprint(test),
        }
        report = {"schema_version": 1, "protocol": {**settings, "benchmark": benchmark}, "stages": []}
        report["stages"].append(make_stage(legacy, test, template, "До расширения",
                                          df[df.cohort == "legacy_pilot"].demo_sha256.nunique()))
    newest = make_stage(train, test, template, "После расширения", df.demo_sha256.nunique())
    if newest["id"] not in {stage["id"] for stage in report["stages"]}:
        if not set(report["stages"][-1]["train_demo_sha256"]) < set(newest["train_demo_sha256"]):
            raise ValueError("Новый этап должен расширять предыдущий набор обучающих матчей")
        if newest["dataset_demos"] <= report["stages"][-1]["dataset_demos"]:
            raise ValueError("Новый этап должен добавлять отдельные демки в датасет")
        report["stages"].append(newest)
    report["dataset_sha256"] = hashlib.sha256(data_path.read_bytes()).hexdigest()
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    save_plot(report)
    print(json.dumps([{key: stage[key] for key in ("label", "dataset_demos", "train_demos", "train_states", "metrics")}
                      for stage in report["stages"]], ensure_ascii=True, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
