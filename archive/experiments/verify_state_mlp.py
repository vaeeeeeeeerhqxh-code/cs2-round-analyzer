"""Independently verify the tabular MLP experiment and preserved baselines."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix

from equipment_features import ENRICHED_POSITION_FEATURES
from verify_event_gru import read, sha

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "data/position_dataset_50/equipment/mlp"
KEYS = ["demo_sha256", "round", "tick", "ct_win"]


def scores(frame, probability):
    y = frame.ct_win.to_numpy()
    counts = frame.groupby(["demo_filename", "round"]).ct_win.transform("size")
    weights = 1 / counts.to_numpy(dtype=float)
    return {"accuracy": float(accuracy_score(y, probability >= .5)),
            "brier": float(brier_score_loss(y, probability)),
            "round_weighted_accuracy": float(accuracy_score(y, probability >= .5, sample_weight=weights)),
            "round_weighted_brier": float(brier_score_loss(y, probability, sample_weight=weights)),
            "confusion_matrix": confusion_matrix(y, probability >= .5, labels=[0, 1]).tolist()}


def comparison_plot(folder, results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    labels = [row["label"].split("\n", 1)[0] for row in results]
    colors = ["#8497AB", "#8497AB", "#44B8AE"]
    for ax, metric, title in zip(axes, ["accuracy", "brier"], ["Accuracy ↑", "Brier ↓"]):
        values = [row[metric] * (100 if metric == "accuracy" else 1) for row in results]
        bars = ax.bar(labels, values, color=colors, width=.58)
        ax.bar_label(bars, labels=[f"{v:.2f}%" if metric == "accuracy" else f"{v:.4f}" for v in values], padding=5)
        ax.set(title=title, ylim=(0, 100 if metric == "accuracy" else max(values) * 1.25))
        ax.grid(axis="y", alpha=.15); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("MLP: проверка другой нейронной архитектуры", fontsize=15, fontweight="bold")
    fig.text(.5, .025, "50 демо: 41 для обучения / 9 для контроля · те же 3 948 состояний\n"
             "LR и MLP: одинаковые 74 признака; GRU дополнительно получает историю событий.\n"
             "Архитектура MLP выбрана на train; контрольные матчи уже использовались ранее.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .13, 1, .94))
    fig.savefig(folder / "comparison.png", dpi=170)
    plt.close(fig)


def verify(folder=FOLDER):
    from state_mlp import StateMLPPredictor

    checks = []
    result = {"status": "failed"}
    def check(name, value):
        checks.append({"name": name, "passed": bool(value)})
        if not value:
            raise ValueError(name)
    def same_scores(name, actual, stored):
        check(name, all(actual[key] == stored[key] if key == "confusion_matrix"
                        else abs(actual[key] - stored[key]) < 1e-10 for key in actual))
    def same_keys(name, actual, expected):
        pd.testing.assert_frame_equal(actual[KEYS].sort_values(KEYS[:3]).reset_index(drop=True),
                                      expected[KEYS].sort_values(KEYS[:3]).reset_index(drop=True), check_exact=True)
        check(name, True)
    try:
        for name, digest in read(folder / "baseline_preservation.json").items():
            check("preserved_" + name, sha(ROOT / name) == digest)
        previous = read(ROOT / "data/history/before_state_mlp/experiment_history.json")["runs"]
        current = read(ROOT / "experiment_history.json")["runs"]
        check("six_old_history_runs_unchanged", len(previous) == 6 and current[:6] == previous)
        states = pd.read_parquet(folder.parent / "position_states.parquet")
        train = states[states.split.eq("train")].reset_index(drop=True)
        test = states[states.split.eq("test")].reset_index(drop=True)
        check("same_50_demos_and_3948_test_states", len(train) == 16324 and len(test) == 3948
              and train.demo_sha256.nunique() == 41 and test.demo_sha256.nunique() == 9
              and set(train.demo_sha256).isdisjoint(set(test.demo_sha256)))
        predictor = StateMLPPredictor(folder).load()
        check("same_74_predictors", predictor.features == list(ENRICHED_POSITION_FEATURES))
        check("no_target_identity_or_future_predictors", not {"ct_win", "winner", "round_end_reason", "split", "demo_filename", "tick", "round"}.intersection(predictor.features))
        stored = pd.read_parquet(folder / "test_predictions.parquet")
        same_keys("test_prediction_keys_labels_exact", stored, test)
        check("unique_test_prediction_keys", not stored.duplicated(KEYS[:3]).any())
        probability = predictor.predict(test)
        check("saved_model_3948_probability_parity", np.allclose(probability, stored.ct_probability, rtol=0, atol=1e-6))
        check("finite_probability_range", np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all())
        report = read(folder / "metrics.json")
        actual = scores(test, stored.ct_probability.to_numpy())
        same_scores("test_metrics_independently_recomputed", actual, report["models"]["С позициями"])
        check("data_fingerprint", report["dataset_sha256"] == sha(folder.parent / "position_states.parquet"))
        protocol = read(folder / "protocol.json")
        selection = read(folder / "validation_selection.json")
        check("frozen_candidates_and_budget", protocol["candidates"] == {"MLP-32": [32], "MLP-64-32": [64, 32]}
              and protocol["training"]["folds"] == 5 and protocol["training"]["seed"] == 42
              and protocol["training"]["max_epochs"] == 35 and protocol["training"]["patience"] == 5)
        check("frozen_whole_demo_partition", set(protocol["train_demo_sha256"]) == set(train.demo_sha256)
              and set(protocol["test_demo_sha256"]) == set(test.demo_sha256)
              and protocol["features"] == predictor.features and protocol["dataset_sha256"] == report["dataset_sha256"])
        def scaler_matches(path, frame):
            values = frame[predictor.features].to_numpy(np.float32)
            mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
            scale = values.std(axis=0, dtype=np.float64).astype(np.float32)
            scale[scale < 1e-6] = 1
            with np.load(path, allow_pickle=False) as saved:
                return np.array_equal(mean, saved["mean"]) and np.array_equal(scale, saved["scale"])
        check("final_scaler_train_only", scaler_matches(folder / "state_scaler.npz", train))
        candidates = report["validation_candidates"]
        check("selection_file_matches_candidates", candidates == selection["validation_candidates"])
        for name, record in candidates.items():
            directory = folder / protocol["candidate_directories"][name]
            oof = pd.read_parquet(directory / "validation_predictions.parquet")
            same_keys(name + "_OOF_keys", oof, train)
            check(name + "_OOF_unique_full_coverage", len(oof) == 16324 and not oof.duplicated(KEYS[:3]).any()
                  and np.array_equal(oof.row_index, np.arange(len(train))))
            same_scores(name + "_OOF_metrics", scores(train, oof.ct_probability.to_numpy()), record)
            seen = []
            for fold in record["folds"]:
                fit_names, val_names = set(fold["train_demos"]), set(fold["validation_demos"])
                seen.extend(val_names)
                prefix = name + "_fold_" + str(fold["fold"])
                check(prefix + "_groups", fit_names.isdisjoint(val_names)
                      and fit_names | val_names == set(train.demo_filename)
                      and (fit_names | val_names).isdisjoint(set(test.demo_filename)))
                fold_dir = directory / f"fold_{fold['fold']}"
                check(prefix + "_scaler_train_only", scaler_matches(fold_dir / "state_scaler.npz", train[train.demo_filename.isin(fit_names)]))
                stored_fold = pd.read_parquet(fold_dir / "validation_predictions.parquet")
                expected = train.index[train.demo_filename.isin(val_names)].to_numpy()
                check(prefix + "_predictions_aligned", np.array_equal(stored_fold.row_index, expected)
                      and np.array_equal(stored_fold.ct_probability, oof.iloc[expected].ct_probability))
                same_keys(prefix + "_keys", stored_fold, train.iloc[expected])
                best_score, best_epoch = float("inf"), 0
                for entry in fold["epochs"]:
                    if entry["validation_round_weighted_brier"] < best_score - protocol["training"]["min_delta"]:
                        best_score, best_epoch = entry["validation_round_weighted_brier"], entry["epoch"]
                check(prefix + "_early_stopping_rule", best_epoch == fold["best_epoch"]
                      and best_score == fold["best_round_weighted_brier"]
                      and len(fold["epochs"]) <= protocol["training"]["max_epochs"])
            check(name + "_fivefold_once_per_demo", len(record["folds"]) == 5 and len(seen) == 41
                  and set(seen) == set(train.demo_filename))
        selected = min(candidates, key=lambda name: candidates[name]["round_weighted_brier"])
        check("candidate_chosen_only_from_CV", selected == report["selected_candidate"] == selection["selected_candidate"])
        best_epochs = [fold["best_epoch"] for fold in candidates[selected]["folds"]]
        check("final_epochs_median_no_test_selection", report["training"]["final_epochs"] == max(1, int(np.median(best_epochs)))
              == selection["final_epochs"] and not report["training"]["test_used_for_selection"]
              and not selection["test_used_for_selection"] and report["training"]["test_inference_passes"] == 1)
        selected_oof = pd.read_parquet(folder / "validation_predictions.parquet")
        check("selected_OOF_saved_exact", selected_oof.equals(pd.read_parquet(folder / protocol["candidate_directories"][selected] / "validation_predictions.parquet")))
        check("history_contains_final_training_epochs", len(read(folder / "training_history.json")["final"]) == report["training"]["final_epochs"])
        check("model_parameters_match_report", predictor.model.count_params() == report["training"]["parameters"])
        sample = test.iloc[:7].copy()
        original = predictor.predict(sample)
        sample["ct_win"] = 1 - sample.ct_win
        sample["winner"] = "future outcome deliberately changed"
        check("target_and_extra_future_fields_ignored", np.array_equal(original, predictor.predict(sample)))
        check("column_order_uses_saved_features", np.array_equal(original, predictor.predict(sample[list(reversed(sample.columns))])))
        baseline = joblib.load(folder.parent / "classic/position_model.joblib")
        check("identical_LR_MLP_inputs", baseline["features"] == predictor.features)
        base_p = baseline["model"].predict_proba(test[predictor.features])[:, list(baseline["model"].classes_).index(1)]
        base_scores = scores(test, base_p)
        same_scores("saved_LR_metrics_still_reproduce", base_scores, read(folder.parent / "classic/position_model_metrics.json")["models"]["С позициями"])
        gru_predictions = pd.read_parquet(folder.parent / "event_gru/test_predictions.parquet")
        same_keys("GRU_same_test_states", gru_predictions, test)
        gru_scores = scores(test, gru_predictions.ct_probability.to_numpy())
        same_scores("preserved_GRU_metrics", gru_scores, read(folder.parent / "event_gru/metrics.json")["models"]["События + позиции"])
        comparison = [{"label": "LR\nпозиции + снаряжение", **base_scores},
                      {"label": "GRU\nсобытия + состояние", **gru_scores},
                      {"label": "MLP\nпозиции + снаряжение", **actual}]
        phases = []
        for name, mask in [("5v5", test.ct_alive.eq(5) & test.t_alive.eq(5)),
                           ("preplant", test.bomb_planted.eq(0)), ("postplant", test.bomb_planted.eq(1))]:
            phases.append({"phase": name, "states": int(mask.sum()), **scores(test.loc[mask], stored.ct_probability.to_numpy()[mask])})
        result.update(status="passed", comparison=comparison, phases=phases)
        comparison_plot(folder, comparison)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["checks"] = checks
        (folder / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    outcome = verify()
    print(json.dumps({"status": outcome["status"], "checks": len(outcome["checks"]),
                      "comparison": outcome["comparison"]}, ensure_ascii=False, indent=2))
