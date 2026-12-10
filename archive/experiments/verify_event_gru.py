"""Independently verify the final event GRU and preserve classical results."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, log_loss

from event_gru_predictor import EventGRUPredictor, prediction_function
from event_tokenizer import EventTokenizer, STATE_FEATURES

ROOT = Path(__file__).resolve().parent
KEYS = ["demo_sha256", "tick"]
VARIANT = "События + позиции"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weights(frame):
    count = frame.groupby(["demo_sha256", "round"]).tick.transform("size").to_numpy(dtype=float)
    value = 1 / count
    return value / value.mean()


def metrics(frame, probability):
    y = frame.ct_win.to_numpy()
    return {"accuracy": float(accuracy_score(y, probability >= .5)),
            "brier": float(brier_score_loss(y, probability)),
            "log_loss": float(log_loss(y, probability, labels=[0, 1])),
            "round_weighted_accuracy": float(accuracy_score(y, probability >= .5, sample_weight=weights(frame))),
            "round_weighted_brier": float(brier_score_loss(y, probability, sample_weight=weights(frame))),
            "confusion_matrix": confusion_matrix(y, probability >= .5, labels=[0, 1]).tolist()}


def expected_scaler(states, events, cap):
    groups = {key: (group.tick.to_numpy(), group.elapsed.to_numpy())
              for key, group in events.sort_values("tick", kind="stable").groupby(["demo_sha256", "round"])}
    auxiliary = np.zeros((len(states), 2), np.float32)
    for i, row in enumerate(states.itertuples()):
        ticks, times = groups[(row.demo_sha256, row.round)]
        n = np.searchsorted(ticks, row.tick, side="right")
        auxiliary[i] = [max(0, row.elapsed - times[n - 1]) / 180, np.log1p(n) / np.log1p(cap)]
    x = np.column_stack([states[STATE_FEATURES].to_numpy(np.float32), auxiliary])
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1
    return mean, scale


def comparison_plot(out, values):
    labels = ["LR без позиций", "LR с позициями", "GRU: события\nи позиции"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    fig.suptitle("Сравнение на одинаковых 9 контрольных матчах", fontsize=15, fontweight="bold")
    for ax, key, title in zip(axes, ["accuracy", "brier"], ["Accuracy ↑", "Brier ↓"]):
        scores = [v[key] * (100 if key == "accuracy" else 1) for v in values]
        bars = ax.bar(labels, scores, color=["#9AA8B6", "#336B87", "#46B9B0"], width=.55)
        ax.bar_label(bars, labels=[f"{s:.2f}%" if key == "accuracy" else f"{s:.4f}" for s in scores], padding=5)
        ax.set(title=title, ylim=(0, 100 if key == "accuracy" else max(scores) * 1.25))
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .025, "50 демо: 41 для обучения · 9 для контроля · одинаковые 3 948 состояний\n"
             "GRU получает дополнительные события; сравнение не изолирует влияние одного порядка.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .1, 1, .93))
    fig.savefig(out / "comparison.png", dpi=170)
    plt.close(fig)


def verify(out):
    checks = []
    result = {"status": "failed", "checks": checks}
    def check(name, condition):
        checks.append({"name": name, "passed": bool(condition)})
        if not condition:
            raise ValueError(name)
    def matching_scores(name, actual, saved, tolerance=1e-12):
        check(name, all(actual[k] == saved[k] if k == "confusion_matrix" else abs(actual[k] - saved[k]) <= tolerance for k in actual))
    try:
        preservation = read(out / "baseline_preservation.json")
        archive = ROOT / "data/history/before_event_gru/experiment_history.json"
        check("frozen_history_archive_sha", sha(archive) == preservation["experiment_history.json"])
        old_runs = read(archive)["runs"]
        check("original_three_history_records_preserved", len(old_runs) == 3 and read(ROOT / "experiment_history.json")["runs"][:3] == old_runs)
        for name, expected in preservation.items():
            if name != "experiment_history.json":
                check("preserved_" + name, sha(ROOT / name) == expected)
        report, protocol = read(out / "metrics.json"), read(out / "protocol.json")
        states_path = ROOT / report["data_file"]
        event_path = ROOT / "data/position_dataset_50/events/events.parquet"
        check("fixed_data_and_event_hashes", sha(states_path) == report["dataset_sha256"] == protocol["dataset_sha256"]
              and sha(event_path) == report["events_sha256"] == protocol["events_sha256"])
        states, events = pd.read_parquet(states_path), pd.read_parquet(event_path)
        train = states[states.split.eq("train")].reset_index(drop=True)
        test = states[states.split.eq("test")].reset_index(drop=True)
        check("frozen_41_train_9_test_counts", len(train) == 16324 and len(test) == 3948
              and train.demo_sha256.nunique() == 41 and test.demo_sha256.nunique() == 9)
        check("train_test_disjoint", set(train.demo_sha256).isdisjoint(set(test.demo_sha256)))
        check("protocol_groups_match_actual_partition", set(protocol["train_demo_sha256"]) == set(train.demo_sha256)
              and set(protocol["test_demo_sha256"]) == set(test.demo_sha256))
        old = pd.read_parquet(ROOT / "data/position_states.parquet")
        pd.testing.assert_frame_equal(test.sort_values(KEYS).reset_index(drop=True), old[old.split.eq("test")].sort_values(KEYS).reset_index(drop=True), check_exact=True)
        check("same_nine_tests_as_classical_stage", True)
        predictor = EventGRUPredictor(out).load()
        stored = pd.read_parquet(out / "test_predictions.parquet")
        pd.testing.assert_frame_equal(stored[KEYS + ["ct_win"]], test[KEYS + ["ct_win"]], check_exact=True)
        probability = predictor.predict(test, events[events.split.eq("test")])
        check("loaded_final_model_matches_all_saved_probabilities", np.allclose(probability, stored.ct_probability, atol=1e-6, rtol=0))
        check("finite_probability_range", np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all())
        actual = metrics(test, stored.ct_probability.to_numpy())
        matching_scores("final_metrics_recomputed", actual, report["models"][VARIANT])
        classic, baseline_report = {}, read(ROOT / "position_model_metrics.json")
        for name, filename in [("Без позиций", "position_baseline_model.joblib"), ("С позициями", "position_model.joblib")]:
            bundle = joblib.load(ROOT / filename)
            p = bundle["model"].predict_proba(test[bundle["features"]])[:, list(bundle["model"].classes_).index(1)]
            classic[name] = metrics(test, p)
            matching_scores("classic_report_still_exact_" + name, classic[name], baseline_report["models"][name])
            matching_scores("comparison_same_classic_probabilities_" + name, classic[name], report["baselines"][name])
        oof = pd.read_parquet(out / "validation_predictions.parquet")
        pd.testing.assert_frame_equal(oof[KEYS + ["ct_win"]], train[KEYS + ["ct_win"]], check_exact=True)
        check("oof_16324_unique_keys_and_41_groups", len(oof) == 16324 and not oof.duplicated(KEYS).any() and oof.demo_sha256.nunique() == 41)
        folds = report["models"][VARIANT]["validation"]["folds"]
        seen = []
        for fold in folds:
            fitting, validating = set(fold["train_demos"]), set(fold["validation_demos"])
            check("fold_disjoint_" + str(fold["fold"]), fitting.isdisjoint(validating) and fitting | validating == set(train.demo_filename)
                  and (fitting | validating).isdisjoint(set(test.demo_filename)))
            seen.extend(validating)
            fold_saved = pd.read_parquet(out / f"fold_{fold['fold']}/validation_predictions.parquet")
            row_ids = train.index[train.demo_filename.isin(validating)].to_numpy()
            check("fold_oof_rows_and_predictions_" + str(fold["fold"]), np.array_equal(fold_saved.row_index, row_ids)
                  and np.allclose(fold_saved.ct_probability, oof.iloc[row_ids].ct_probability, atol=1e-12, rtol=0))
            fit_states = train[train.demo_filename.isin(fitting)]
            fit_events = events[events.demo_filename.isin(fitting)]
            token = EventTokenizer.load(out / f"fold_{fold['fold']}")
            for field in ["weapon", "grenade"]:
                values = sorted({str(v or "").lower().removeprefix("weapon_") for v in fit_events[field].fillna("") if v})
                check(f"fold_{fold['fold']}_{field}_train_only_vocabulary", getattr(token, field) == {"PAD": 0, "UNK": 1, **{v: i + 2 for i, v in enumerate(values)}})
            mean, scale = expected_scaler(fit_states, fit_events, token.max_events)
            check("fold_train_only_scaler_" + str(fold["fold"]), np.array_equal(token.state_mean, mean) and np.array_equal(token.state_scale, scale))
        check("five_validation_groups_cover_training_once", len(folds) == 5 and len(seen) == 41 and set(seen) == set(train.demo_filename))
        check("final_epoch_train_cv_median", report["training"]["final_epochs"] == max(1, int(np.median([f["best_epoch"] for f in folds]))))
        check("oof_brier_recomputed", abs(metrics(train, oof.ct_probability.to_numpy())["round_weighted_brier"] - report["models"][VARIANT]["validation"]["round_weighted_brier"]) < 1e-12)
        mean, scale = expected_scaler(train, events[events.split.eq("train")], predictor.tokenizer.max_events)
        check("final_36_state_features_scaler_train_only", len(mean) == 36 and np.array_equal(mean, predictor.tokenizer.state_mean) and np.array_equal(scale, predictor.tokenizer.state_scale))
        for field in ["weapon", "grenade"]:
            values = sorted({str(v or "").lower().removeprefix("weapon_") for v in events.loc[events.split.eq("train"), field].fillna("") if v})
            check("final_train_only_vocabulary_" + field, getattr(predictor.tokenizer, field) == {"PAD": 0, "UNK": 1, **{v: i + 2 for i, v in enumerate(values)}})
        check("context_256_covers_all_observed_rounds", predictor.tokenizer.max_events == 256 and max(events.groupby(["demo_sha256", "round"]).size()) <= 256
              and report["context"]["train"]["truncated_states"] == report["context"]["test"]["truncated_states"] == 0)
        sample = test.iloc[[0, 20, 60, 80, 120]].copy().reset_index(drop=True)
        token = predictor.tokenizer
        encoded = token.transform(sample, events)
        future = events.groupby(["demo_sha256", "round"], sort=False).tail(1).copy()
        future["tick"], future["elapsed"] = future.tick + 1000000000, future.elapsed + 1000000
        changed = token.transform(sample, pd.concat([events, future], ignore_index=True))
        check("future_events_cannot_change_inputs", np.array_equal(encoded.categoricals, changed.categoricals) and np.array_equal(encoded.numbers, changed.numbers) and np.array_equal(encoded.states, changed.states))
        flipped = sample.copy(); flipped["ct_win"] = 1 - flipped.ct_win
        flip = token.transform(flipped, events)
        check("target_ignored_by_input_encoder", np.array_equal(encoded.categoricals, flip.categoricals) and np.array_equal(encoded.states, flip.states))
        unknown = events.copy(); unknown["weapon"] = "__unseen_weapon__"
        unknown_encoded = token.transform(sample, unknown)
        check("unseen_weapon_maps_to_UNK", all(np.all(unknown_encoded.categoricals[i, :length, 1] == 1) for i, length in enumerate(unknown_encoded.lengths)))
        rejected = False
        try: EventTokenizer().fit(train, events)
        except ValueError: rejected = True
        check("tokenizer_fit_rejects_test_events", rejected)
        synthetic = pd.concat([events.iloc[[0]].copy()] * 300, ignore_index=True)
        synthetic["demo_sha256"], synthetic["round"] = "synthetic", 1
        synthetic["tick"], synthetic["elapsed"] = np.arange(300), np.arange(300, dtype=float)
        synthetic["event_type"] = "DAMAGE"
        query = sample.iloc[[0]].copy(); query["demo_sha256"], query["round"], query["tick"], query["elapsed"] = "synthetic", 1, 299, 299.
        truncated = token.transform(query, synthetic)
        check("strict_256_recent_event_window", truncated.lengths[0] == 256 and truncated.full_lengths[0] == 300
              and abs(float(truncated.numbers[0, 0, 8]) - 44 / 180) < 1e-6)
        inputs = encoded.inputs(np.arange(len(sample)))
        padded = {name: np.pad(value, ((0, 0), (0, 17), (0, 0))) if value.ndim == 3 else
                  np.pad(value, ((0, 0), (0, 17))) if name != "state" else value for name, value in inputs.items()}
        forward = prediction_function(predictor.model, predictor._tf)
        check("right_padding_mask_invariance", np.allclose(forward(inputs).numpy(), forward(padded).numpy(), atol=1e-6, rtol=0))
        comparison_plot(out, [classic["Без позиций"], classic["С позициями"], actual])
        fig, ax = plt.subplots(figsize=(8, 4))
        for fold in folds: ax.plot([e["epoch"] for e in fold["epochs"]], [e["validation_round_weighted_brier"] for e in fold["epochs"]], label=f"Fold {fold['fold']}")
        ax.set(xlabel="Epoch", ylabel="Round-weighted validation Brier", title="Validation on training demos only")
        ax.legend(); ax.grid(alpha=.15); fig.tight_layout(); fig.savefig(out / "training_curves.png", dpi=150); plt.close(fig)
        result.update(status="passed", neural_metrics=actual, classic_metrics=classic,
                      model_sha256=sha(out / "model.keras"), baseline_provenance=preservation)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (out / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "data/position_dataset_50/event_gru")
    result = verify(parser.parse_args().model_dir.resolve())
    print(json.dumps({"status": result["status"], "checks": len(result["checks"]), "metrics": result["neural_metrics"]}, ensure_ascii=False, indent=2))
