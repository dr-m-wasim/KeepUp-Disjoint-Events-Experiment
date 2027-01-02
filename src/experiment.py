"""Run every experiment over every seed and save the results."""
import json
import platform
from datetime import datetime, timezone

import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score

from src.checks import safe_merge
from src.data import load_table, split
from src.entailment import add_entailment
from src.features import build_features
from src.models import build_model
from src.sentiment import add_title_sentiment
from src.stance import add_comment_totals, load_stance


def run_once(
    df: pd.DataFrame, cfg: dict, groups: list[str], models: list[str], seed: int, strategy: str,
    stance: pd.DataFrame | None = None,
) -> dict:
    """Choose a model on validation data, then score it once on test data.

    `stance` holds the predicted stance made for this split and seed.
    """
    if stance is not None:
        df = safe_merge(df, stance, on="post_id", min_match=1.0)
    target = cfg["columns"]["target"]
    features = build_features(df, groups)
    train, val, test = split(df, cfg, seed, strategy)

    best_name, best_model, best_f1 = None, None, -1.0
    for name in models:
        model = build_model(name, features, seed)
        model.fit(features.loc[train.index], train[target])
        val_f1 = f1_score(val[target], model.predict(features.loc[val.index]), average="macro")
        if val_f1 > best_f1:
            best_name, best_model, best_f1 = name, model, val_f1

    predicted = best_model.predict(features.loc[test.index])
    return {
        "split": strategy,
        "seed": seed,
        "model": best_name,
        "val_f1": best_f1,
        "test_f1": f1_score(test[target], predicted, average="macro"),
        "test_accuracy": accuracy_score(test[target], predicted),
        "n_test": len(test),
    }


def run_experiments(cfg: dict) -> pd.DataFrame:
    df = load_table(cfg, "posts")
    if any("title" in groups for groups in cfg["experiments"].values()):
        df = add_title_sentiment(df, cfg)
    if any(g in ("entailment", "claim_entailment") for groups in cfg["experiments"].values() for g in groups):
        df = add_entailment(df, cfg)
    used = {g for groups in cfg["experiments"].values() for g in groups}
    stance = {}
    if used & {"stance", "human_stance"}:
        comments = load_table(cfg, "comments")
        if "stance" in used:
            stance = {
                (s, seed): load_stance(df, comments, cfg, seed, s)
                for s in cfg["split"]["strategies"] for seed in cfg["seeds"]
            }
        df = add_comment_totals(df, comments)
    plan = [(name, groups, cfg["models"]) for name, groups in cfg["experiments"].items()]
    # Always-guess-the-commonest-class baseline: real models must beat this.
    plan.append(("majority_baseline", plan[0][1], ["majority"]))
    jobs = [(s, *p, seed) for s in cfg["split"]["strategies"] for p in plan for seed in cfg["seeds"]]
    scores = Parallel(n_jobs=cfg.get("jobs", 1))(
        delayed(run_once)(
            df, cfg, groups, models, seed, strategy, stance[strategy, seed] if "stance" in groups else None
        )
        for strategy, _, groups, models, seed in jobs
    )
    rows = [{"experiment": job[1], **score} for job, score in zip(jobs, scores)]

    runs = pd.DataFrame(rows)
    summary = (
        runs.groupby(["split", "experiment"], sort=False)[["test_f1", "test_accuracy"]]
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
