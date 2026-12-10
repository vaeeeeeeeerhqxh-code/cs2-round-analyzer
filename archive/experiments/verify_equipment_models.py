"""Audit equipment-enriched models against preserved 50-demo baselines."""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from equipment_features import ENRICHED_BASE_FEATURES, ENRICHED_POSITION_FEATURES
from event_gru_predictor import EventGRUPredictor, prediction_function, state_input_width
from event_tokenizer import EventTokenizer
from verify_event_gru import read, sha, metrics

ROOT = Path(__file__).resolve().parent
KEYS = ["demo_sha256", "tick"]
VARIANT = "События + позиции"


def expected_scaler(states, events, features, cap):
    groups = {key: (g.tick.to_numpy(), g.elapsed.to_numpy()) for key, g in
              events.sort_values("tick", kind="stable").groupby(["demo_sha256", "round"])}
    aux = np.zeros((len(states), 2), np.float32)
    for i, row in enumerate(states.itertuples()):
        ticks, times = groups[(row.demo_sha256, row.round)]
        n = np.searchsorted(ticks, row.tick, side="right")
        aux[i] = [max(0, row.elapsed - times[n - 1]) / 180, np.log1p(n) / np.log1p(cap)]
    x = np.column_stack([states[features].to_numpy(np.float32), aux])
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1
    return mean, scale


def expected_vocab(events, field):
    values = sorted({str(v or "").lower().removeprefix("weapon_")
                     for v in events[field].fillna("") if v})
    return {"PAD": 0, "UNK": 1, **{v: i + 2 for i, v in enumerate(values)}}


def plot_comparison(folder, before, after):
    abbreviations = {"Логистическая регрессия": "LR", "Случайный лес": "RF",
                     "Градиентный бустинг": "HistGB", "GRU + события и позиции": "GRU"}
    labels = [f"{name}\n{abbreviations.get(a['algorithm'], a['algorithm'])} → "
              f"{abbreviations.get(b['algorithm'], b['algorithm'])}"
              for name, a, b in zip(["Без позиций", "С позициями", "События + позиции"], before, after)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(3)
    fig.suptitle("Оружие, броня и гранаты: сравнение на тех же 9 матчах", fontsize=15, fontweight="bold")
    for ax, field, title in zip(axes, ["accuracy", "brier"], ["Accuracy ↑", "Brier ↓"]):
        multiplier = 100 if field == "accuracy" else 1
        for delta, values, color, label in [(-.19, before, "#8497AB", "Прежние признаки"),
                                           (.19, after, "#44B8AE", "+ оружие, броня, гранаты")]:
            scores = [v[field] * multiplier for v in values]
            bars = ax.bar(x + delta, scores, width=.36, color=color, label=label)
            ax.bar_label(bars, labels=[f"{v:.2f}%" if field == "accuracy" else f"{v:.4f}" for v in scores], padding=5, fontsize=9)
        ax.set(title=title, xticks=x, xticklabels=labels,
               ylim=(0, 100 if field == "accuracy" else max(v[field] for v in before + after) * 1.25))
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="y", alpha=.15); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.text(.5, .025, "50 демо: 41 для обучения / 9 для контроля · одни и те же 3 948 состояний\n"
             "Алгоритмы обычных моделей выбираются по обучающей валидации; контроль уже использовался ранее.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .11, 1, .94)); fig.savefig(folder / "comparison.png", dpi=170); plt.close(fig)


def verify(folder):
    checks, result = [], {"status": "failed"}
    def check(name, value):
        checks.append({"name": name, "passed": bool(value)})
        if not value: raise ValueError(name)
    def same_scores(name, actual, saved, atol=1e-12):
        check(name, all(actual[k] == saved[k] if k == "confusion_matrix" else abs(actual[k] - saved[k]) <= atol for k in actual))
    def same_frame(name, a, b, keys=KEYS):
        pd.testing.assert_frame_equal(a.sort_values(keys).reset_index(drop=True), b.sort_values(keys).reset_index(drop=True), check_exact=True)
        check(name, True)
    try:
        preserved = read(folder / "baseline_preservation.json")
        for name, expected in preserved.items():
            source = ROOT / "data/history/before_equipment/experiment_history.json" if name == "experiment_history.json" else ROOT / name
            check("preserved_" + name, sha(source) == expected)
        old_history = read(ROOT / "data/history/before_equipment/experiment_history.json")["runs"]
        current_history = read(ROOT / "experiment_history.json")["runs"]
        check("four_original_history_runs_exact", len(old_history) == 4 and current_history[:4] == old_history)
        old_states = pd.read_parquet(ROOT / "data/position_dataset_50/position_states.parquet")
        states = pd.read_parquet(folder / "position_states.parquet")
        players = pd.read_parquet(folder / "player_equipment.parquet")
        old_players = pd.read_parquet(ROOT / "data/position_dataset_50/player_positions.parquet")
        events = pd.read_parquet(ROOT / "data/position_dataset_50/events/events.parquet")
        check("enriched_counts_and_unique_keys", states.shape == (20272, 81) and len(players) == 202720
              and not states.duplicated(KEYS).any() and not players.duplicated(KEYS + ["steamid"]).any())
        same_frame("all_old_state_values_labels_and_splits_exact", states[old_states.columns], old_states)
        same_frame("all_old_player_values_exact", players[old_players.columns], old_players, KEYS + ["steamid"])
        check("dataset_quality_passed", read(folder / "data_validation.json")["status"] == "passed")
        train = states[states.split.eq("train")].reset_index(drop=True)
        test = states[states.split.eq("test")].reset_index(drop=True)
        check("frozen_41_9_whole_demo_partition", len(train) == 16324 and len(test) == 3948
              and train.demo_sha256.nunique() == 41 and test.demo_sha256.nunique() == 9
              and set(train.demo_sha256).isdisjoint(set(test.demo_sha256)))
        classic_report = read(folder / "classic/position_model_metrics.json")
        gru_dir = folder / "event_gru"
        gru_report, protocol = read(gru_dir / "metrics.json"), read(gru_dir / "protocol.json")
        old_protocol = read(ROOT / "data/position_dataset_50/event_gru/protocol.json")
        check("same_GRU_architecture_and_training_settings", protocol["architecture"] == old_protocol["architecture"] and protocol["training"] == old_protocol["training"])
        check("protocol_partition_is_actual_train_and_test", set(protocol["train_demo_sha256"]) == set(train.demo_sha256) and set(protocol["test_demo_sha256"]) == set(test.demo_sha256))
        check("new_data_old_source_and_unchanged_event_hashes", sha(folder / "position_states.parquet") == classic_report["dataset_sha256"] == gru_report["dataset_sha256"] == protocol["dataset_sha256"]
              and sha(ROOT / "data/position_dataset_50/position_states.parquet") == classic_report["source_state_dataset_sha256"] == gru_report["source_state_dataset_sha256"]
              and sha(ROOT / "data/position_dataset_50/events/events.parquet") == protocol["events_sha256"] == gru_report["events_sha256"] and len(events) == 87017)
        check("test_snapshot_fingerprints_match", classic_report["test_snapshot_keys_sha256"] == gru_report["test_snapshot_keys_sha256"])
        before, after, probability_vectors = [], [], []
        old_classic = read(ROOT / "position_model_metrics.json")
        for variant, filename, features in [("Без позиций", "position_baseline_model.joblib", ENRICHED_BASE_FEATURES),
                                             ("С позициями", "position_model.joblib", ENRICHED_POSITION_FEATURES)]:
            for stage, path, report, expected_features in [("before", ROOT / filename, old_classic, None),
                                                          ("after", folder / "classic" / filename, classic_report, features)]:
                bundle = joblib.load(path); saved = report["models"][variant]
                if expected_features is not None:
                    check("equipment_feature_order_" + variant, bundle["features"] == list(expected_features) and bundle["feature_set"] == "equipment")
                    check("train_CV_selected_" + variant, saved["algorithm"] == min(saved["validation_brier"], key=saved["validation_brier"].get))
                    for algorithm, cv in saved["validation"].items():
                        seen = []
                        for fold in cv["folds"]:
                            fit, val = set(fold["train_demos"]), set(fold["validation_demos"]); seen.extend(val)
                            check(f"classic_{variant}_{algorithm}_fold{fold['fold']}", fit.isdisjoint(val) and fit | val == set(train.demo_filename) and (fit | val).isdisjoint(set(test.demo_filename)))
                        check(f"classic_{variant}_{algorithm}_covers_once", len(cv["folds"]) == 5 and len(seen) == 41 and set(seen) == set(train.demo_filename))
                p = bundle["model"].predict_proba(test[bundle["features"]])[:, list(bundle["model"].classes_).index(1)]
                score = metrics(test, p); same_scores(stage + "_classic_metrics_" + variant, score, saved, 1e-10)
                score.update(algorithm=saved["algorithm"], variant=variant)
                (before if stage == "before" else after).append(score)
                probability_vectors.append((stage, variant, p))
        for stage, model_dir, report in [("before", ROOT / "data/position_dataset_50/event_gru", read(ROOT / "data/position_dataset_50/event_gru/metrics.json")),
                                          ("after", gru_dir, gru_report)]:
            predictor = EventGRUPredictor(model_dir).load()
            if stage == "after": check("new_GRU_74_plus_2", predictor.tokenizer.state_features == list(ENRICHED_POSITION_FEATURES) and state_input_width(predictor.model) == 76)
            else: check("old_GRU_34_plus_2_still_loads", len(predictor.tokenizer.state_features) == 34 and state_input_width(predictor.model) == 36)
            stored = pd.read_parquet(model_dir / "test_predictions.parquet")
            same_frame(stage + "_NN_test_keys_labels", stored[KEYS + ["ct_win"]], test[KEYS + ["ct_win"]])
            p = predictor.predict(test, events[events.split.eq("test")])
            check(stage + "_saved_NN_full_probability_parity", np.allclose(p, stored.ct_probability, atol=1e-6, rtol=0))
            check(stage + "_NN_finite_probabilities", np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all())
            score = metrics(test, stored.ct_probability.to_numpy()); same_scores(stage + "_NN_metrics", score, report["models"][VARIANT])
            score.update(algorithm=report["models"][VARIANT]["algorithm"], variant=VARIANT)
            (before if stage == "before" else after).append(score); probability_vectors.append((stage, VARIANT, stored.ct_probability.to_numpy()))
        oof = pd.read_parquet(gru_dir / "validation_predictions.parquet")
        same_frame("OOF_keys_labels", oof[KEYS + ["ct_win"]], train[KEYS + ["ct_win"]])
        check("OOF_16324_unique_41_demos", len(oof) == 16324 and not oof.duplicated(KEYS).any() and oof.demo_sha256.nunique() == 41)
        folds = gru_report["models"][VARIANT]["validation"]["folds"]; seen = []
        for fold in folds:
            fit, val = set(fold["train_demos"]), set(fold["validation_demos"]); seen.extend(val)
            check("GRU_fold_disjoint_" + str(fold["fold"]), fit.isdisjoint(val) and fit | val == set(train.demo_filename) and (fit | val).isdisjoint(set(test.demo_filename)))
            token = EventTokenizer.load(gru_dir / f"fold_{fold['fold']}")
            fs, fe = train[train.demo_filename.isin(fit)], events[events.demo_filename.isin(fit)]
            mean, scale = expected_scaler(fs, fe, token.state_features, token.max_events)
            check("fold_train_only_76_scaler_" + str(fold["fold"]), token.state_features == list(ENRICHED_POSITION_FEATURES) and len(mean) == 76 and np.array_equal(mean, token.state_mean) and np.array_equal(scale, token.state_scale))
            for field in ["weapon", "grenade"]: check(f"fold{fold['fold']}_{field}_train_only", getattr(token, field) == expected_vocab(fe, field))
            stored_fold = pd.read_parquet(gru_dir / f"fold_{fold['fold']}/validation_predictions.parquet")
            rows = train.index[train.demo_filename.isin(val)].to_numpy()
            check("fold_OOF_alignment_" + str(fold["fold"]), np.array_equal(rows, stored_fold.row_index) and np.allclose(stored_fold.ct_probability, oof.iloc[rows].ct_probability, atol=1e-12, rtol=0))
        check("GRU_5fold_covers_once", len(folds) == 5 and len(seen) == 41 and set(seen) == set(train.demo_filename))
        check("epoch_median_train_only", gru_report["training"]["final_epochs"] == max(1, int(np.median([f["best_epoch"] for f in folds]))) and not gru_report["training"]["test_used_for_selection"])
        check("OOF_Brier_recomputed", abs(metrics(train, oof.ct_probability.to_numpy())["round_weighted_brier"] - gru_report["models"][VARIANT]["validation"]["round_weighted_brier"]) < 1e-12)
        token = predictor.tokenizer; mean, scale = expected_scaler(train, events[events.split.eq("train")], token.state_features, token.max_events)
        check("final_train_only_76_scaler", np.array_equal(mean, token.state_mean) and np.array_equal(scale, token.state_scale))
        for field in ["weapon", "grenade"]: check("final_" + field + "_train_only", getattr(token, field) == expected_vocab(events[events.split.eq("train")], field))
        sample = test.iloc[[0, 20, 60, 80, 120]].copy().reset_index(drop=True); encoded = token.transform(sample, events)
        future = events.groupby(["demo_sha256", "round"], sort=False).tail(1).copy(); future["tick"], future["elapsed"] = future.tick + 1000000000, future.elapsed + 1000000
        changed = token.transform(sample, pd.concat([events, future], ignore_index=True))
        check("future_events_ignored", all(np.array_equal(getattr(encoded, name), getattr(changed, name)) for name in ["categoricals", "numbers", "states"]))
        flipped = sample.copy(); flipped["ct_win"] = 1 - flipped.ct_win
        flipped_encoded = token.transform(flipped, events)
        check("target_not_input", all(np.array_equal(getattr(encoded, name), getattr(flipped_encoded, name)) for name in ["categoricals", "numbers", "states"]))
        unknown = events.copy(); unknown["weapon"] = "__unseen_weapon__"; unknown = token.transform(sample, unknown)
        check("unknown_weapon_is_UNK", all(np.all(unknown.categoricals[i, :length, 1] == 1) for i, length in enumerate(unknown.lengths)))
        rejected = False
        try: EventTokenizer(state_features=ENRICHED_POSITION_FEATURES).fit(train, events)
        except ValueError: rejected = True
        check("fit_rejects_test_events", rejected)
        inputs = encoded.inputs(np.arange(len(sample))); padded = {name: (np.pad(value, ((0, 0), (0, 17), (0, 0))) if value.ndim == 3 else np.pad(value, ((0, 0), (0, 17)))) if name != "state" else value for name, value in inputs.items()}
        forward = prediction_function(predictor.model, predictor._tf)
        check("new_GRU_padding_invariant", np.allclose(forward(inputs).numpy(), forward(padded).numpy(), atol=1e-6, rtol=0))
        check("same_256_context_without_truncation", token.max_events == 256 and gru_report["context"]["train"]["truncated_states"] == gru_report["context"]["test"]["truncated_states"] == 0)
        phase_comparison = []
        for stage, variant, p in probability_vectors:
            for name, mask in [("5v5", test.ct_alive.eq(5) & test.t_alive.eq(5)), ("preplant", test.bomb_planted.eq(0)), ("postplant", test.bomb_planted.eq(1))]:
                phase_comparison.append({"stage": stage, "variant": variant, "phase": name, "states": int(mask.sum()), **metrics(test.loc[mask], p[mask])})
        plot_comparison(folder, before, after)
        result.update(status="passed", before=before, after=after, phases=phase_comparison,
                      old_baseline_hashes=preserved, states=3948, train_demos=41, test_demos=9)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"; raise
    finally:
        result["checks"] = checks
        (folder / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "data/position_dataset_50/equipment")
    result = verify(parser.parse_args().folder.resolve())
    print(json.dumps({"status": result["status"], "checks": len(result["checks"]), "before": result["before"], "after": result["after"]}, ensure_ascii=False, indent=2))
