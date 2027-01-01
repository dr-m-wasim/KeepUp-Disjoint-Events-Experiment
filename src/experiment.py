"""Run every experiment over every seed and save the results."""
import json
import platform
from datetime import datetime, timezone

import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score

from src.data import split
from src.features import build_features
from src.models import build_model


def run_once(df: pd.DataFrame, cfg: dict, groups: list[str], models: list[str], seed: int) -> dict:
    """Choose a model on validation data, then score it once on test data."""
    target = cfg["columns"]["target"]
    features = build_features(df, groups)
    train, val, test = split(df, cfg, seed)

    best_name, best_model, best_f1 = None, None, -1.0
    for name in models:
        model = build_model(name, features, seed)
        model.fit(features.loc[train.index], train[target])
        val_f1 = f1_score(val[target], model.predict(features.loc[val.index]), average="macro")
        if val_f1 > best_f1:
            best_name, best_model, best_f1 = name, model, val_f1

    predicted = best_model.predict(features.loc[test.index])
    return {
        "seed": seed,
        "model": best_name,
        "val_f1": best_f1,
        "test_f1": f1_score(test[target], predicted, average="macro"),
        "test_accuracy": accuracy_score(test[target], predicted),
        "n_test": len(test),
    }


def run_experiments(cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(cfg["paths"]["processed"])
    rows = []
    for name, groups in cfg["experiments"].items():
        for seed in cfg["seeds"]:
            rows.append({"experiment": name, **run_once(df, cfg, groups, cfg["models"], seed)})
    # Always-guess-the-commonest-class baseline: real models must beat this.
    any_groups = next(iter(cfg["experiments"].values()))
    for seed in cfg["seeds"]:
        rows.append({"experiment": "majority_baseline", **run_once(df, cfg, any_groups, ["majority"], seed)})

    runs = pd.DataFrame(rows)
    summary = (
        runs.groupby("experiment", sort=False)[["test_f1", "test_accuracy"]]
        .agg(["mean", "std"])
        .round(3)
    )
    summary.columns = ["_".join(c) for c in summary.columns]

    out = cfg["paths"]["results"]
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False)
    summary.to_csv(out / "summary.csv")
    info = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "config": cfg,
    }
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    print(f"\n{summary.to_string()}\n\nsaved to {out}")
    return summary
