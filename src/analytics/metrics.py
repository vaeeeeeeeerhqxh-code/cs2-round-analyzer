"""Оценка вероятностей и отбор ошибочных состояний."""

import numpy as np
import pandas as pd

from .data import ROUND


def evaluate(frame):
    if frame.empty:
        return None
    y, p = frame["ct_win"], frame["p_ct"]
    if not y.isin([0, 1]).all() or not p.between(0, 1).all():
        raise ValueError("Для оценки нужны исходы 0/1 и вероятности от 0 до 1.")
    prediction = (p >= 0.5).astype(int)
    # Первая координата — факт, вторая — прогноз. Порядок в обеих осях T, CT.
    matrix = np.zeros((2, 2), dtype=int)
    np.add.at(matrix, (y.to_numpy(dtype=int), prediction.to_numpy()), 1)
    rows = []
    for i, side in enumerate(("T", "CT")):
        hit, actual, called = matrix[i, i], matrix[i].sum(), matrix[:, i].sum()
        rows.append({"Класс": side, "Precision": hit / called if called else np.nan,
                     "Recall": hit / actual if actual else np.nan,
                     "F1": 2 * hit / (actual + called) if actual + called else np.nan,
                     "Состояний": actual})
    squared_error = (p - y) ** 2
    by_round = frame.assign(squared_error=squared_error).groupby(ROUND)["squared_error"].mean()
    return {"accuracy": float((prediction == y).mean()), "brier": float(squared_error.mean()),
            "round_brier": float(by_round.mean()), "matrix": matrix,
            "classes": pd.DataFrame(rows)}


def reliability(frame, bins=10):
    edges = np.arange(bins + 1) / bins
    # Интервалы закрыты слева. Вероятность 1 включается в последний интервал.
    groups = np.minimum(np.searchsorted(edges, frame["p_ct"], side="right") - 1, bins - 1)
    values = frame.groupby(groups).agg(count=("ct_win", "size"), mean_p=("p_ct", "mean"),
                                       observed=("ct_win", "mean")).reindex(range(bins))
    values["count"] = values["count"].fillna(0).astype(int)
    values["interval"] = [f"[{a:.0%}, {b:.0%}{']' if i == bins - 1 else ')'}"
                          for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    return values.reset_index(drop=True)


def errors(frame, one_per_round=True):
    predicted = (frame["p_ct"] >= 0.5).astype(int)
    wrong = frame.loc[predicted.ne(frame["ct_win"])].copy()
    wrong["prediction"] = predicted.loc[wrong.index]
    wrong["confidence"] = np.maximum(wrong["p_ct"], 1 - wrong["p_ct"])
    wrong = wrong.sort_values(["confidence", *ROUND, "tick"], ascending=[False, True, True, True])
    return wrong.drop_duplicates(ROUND) if one_per_round else wrong


def candidates(report, cohort):
    rows = []
    for features, variant in report["models"].items():
        for algorithm, result in variant["candidate_test_metrics"].items():
            score = result if cohort is None else result["test_cohorts"][cohort]
            rows.append({"Признаки": features, "Алгоритм": algorithm,
                         "Состояний": score["states"], "Accuracy": score["accuracy"],
                         "Brier по состояниям": score["brier"],
                         "Brier с равным весом раундов": score["round_weighted_brier"]})
    return pd.DataFrame(rows)
