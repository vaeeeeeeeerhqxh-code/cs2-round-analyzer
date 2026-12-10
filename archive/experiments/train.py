"""Train tabular candidates and choose using whole-demo cross-validation only."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from threadpoolctl import threadpool_limits

from train_position_model import evaluate, fit_weighted, grouped_cv, model_candidates, round_weights

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data_file = ROOT / "data" / "cs2-round-states.parquet"
    manifest = json.loads((ROOT / "data" / "dataset-manifest.json").read_text())
    if hashlib.sha256(data_file.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("Dataset checksum does not match the source manifest")
    df = pd.read_parquet(data_file)
    ct_reasons = {"bomb_defusal", "t_eliminated", "time_ran_out"}
    if not set(df.round_end_reason.unique()) <= ct_reasons | {"ct_eliminated", "bomb_exploded"}:
        raise ValueError("Unexpected round outcome")
    df["ct_win"] = df.round_end_reason.isin(ct_reasons).astype(int)
    df = df.sort_values(["demo_sha256", "tick"]).reset_index(drop=True)
    # В этом фиксированном выпуске набора ровно четыре состояния на раунд.
    sizes = df.groupby("demo_sha256").size()
    if (sizes % 4 != 0).any():
        raise ValueError("Source no longer has four snapshots per round")
    df["_round"] = df.groupby("demo_sha256").cumcount() // 4
    if (df.groupby(["demo_sha256", "_round"]).round_end_reason.nunique() != 1).any():
        raise ValueError("Source snapshot order no longer identifies complete rounds")
    train = df[df.split == "train"].copy().reset_index(drop=True)
    test = df[df.split == "test"].copy().reset_index(drop=True)
    assert set(train.demo_sha256).isdisjoint(test.demo_sha256)
    not_features = {"demo_id", "demo_filename", "demo_sha256", "tick", "split", "round_end_reason", "ct_win", "_round"}
    features = [name for name in df.columns if name not in not_features]
    X_train = pd.get_dummies(train[features], dummy_na=True, dtype=int)
    X_test = pd.get_dummies(test[features], dummy_na=True, dtype=int).reindex(columns=X_train.columns, fill_value=0)
    # Заполнение пропусков и масштабирование обучаются отдельно в каждом fold.
    fill_values = X_train.median(numeric_only=True).fillna(0)
    selected, validation = grouped_cv(X_train, train.ct_win, train, args.folds,
        demo_column="demo_sha256", round_column="_round")
    train_weights = round_weights(train, "demo_sha256", "_round")
    test_weights = round_weights(test, "demo_sha256", "_round")
    results, fitted = {}, {}
    for name, candidate in model_candidates().items():
        fitted[name] = fit_weighted(candidate, X_train, train.ct_win, train_weights)
        probability = fitted[name].predict_proba(X_test)[:, 1]
        results[name] = {**evaluate(test.ct_win, probability, test_weights),
            "selected": name == selected,
            "validation_brier": validation[name]["round_weighted_brier"]}
        print(f"{name}: test accuracy={results[name]['accuracy']:.3f}, Brier={results[name]['brier']:.3f}", flush=True)
    model = fitted[selected]
    probability = model.predict_proba(X_test)[:, 1]
    joblib.dump({"model": model, "features": features, "columns": X_train.columns.tolist(),
        "fill_values": fill_values, "algorithm": selected}, args.output_dir / "model.joblib")
    pd.DataFrame({"demo_filename": test.demo_filename.to_numpy(), "tick": test.tick.to_numpy(),
        "actual_ct_win": test.ct_win.to_numpy(), "predicted_ct_probability": probability,
        "algorithm": selected}).to_csv(args.output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    (args.output_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    details = {"selected": selected, "selection_metric": "out_of_fold_round_weighted_brier",
        "train_demos": int(train.demo_sha256.nunique()), "test_demos": int(test.demo_sha256.nunique()),
        "train_states": len(train), "test_states": len(test), "validation": validation,
        "test_note": "The fixed test split was previously inspected; model selection uses train CV only."}
    (args.output_dir / "model_training_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    plt.figure(figsize=(8, 4))
    plt.bar(results.keys(), [value["accuracy"] for value in results.values()], color="#336B87")
    plt.ylabel("Доля верных прогнозов на тестовых матчах")
    plt.ylim(0, 1)
    plt.xticks(rotation=12, ha="right")
    plt.tight_layout()
    plt.savefig(args.output_dir / "model_comparison.png", dpi=160)
    plt.close()
    print(f"Saved selected model: {selected}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
