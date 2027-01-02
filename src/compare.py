"""The final comparison: every model on the same test posts, on random and event splits.

Seeds are not independent experiments, because they share posts, and posts of one story are
alike. So besides the spread over seeds, each score gets an interval from resampling whole
stories: how much would it change had other stories been collected?

With k folds, each run of k seeds tests every post exactly once (see `split`). "Pooled" scores
use all posts of such a full set together, so large stories do not distort single folds.
"""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.data import load_table, split
from src.experiment import summarise

REFERENCE = "keepup"  # every other model is compared with this one
TUNED = "tuned_keepup"  # and, if it was trained, with this one
BASELINES = {  # name in runs.csv -> name in the table
    "majority_baseline": "commonest_label", "text": "tfidf_title", "text_comments": "tfidf_title_comments",
}
REPEATS = 5000


def event_label_baseline(posts: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Guess the commonest training label of the post's event, without reading the post.
    Events not seen in training, or tied, get the commonest training label overall."""
    target, rows = cfg["columns"]["target"], []
    for strategy in cfg["split"]["strategies"]:
        for seed in cfg["seeds"]:
            train, _, test = split(posts, cfg, seed, strategy)
            overall = int(train[target].mean() > 0.5)
            share = test["event_id"].map(train.groupby("event_id")[target].mean())
            guess = (share > 0.5).astype(int).where(share.notna() & (share != 0.5), overall)
            rows.append(pd.DataFrame({
                "post_id": test["post_id"], "label": test[target], "guess": guess,
                "split": strategy, "experiment": "event_label", "seed": seed,
            }))
    return pd.concat(rows, ignore_index=True)


def collect_predictions(posts: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per model, split, seed and test post, from the saved results of `train` and `fusion`."""
    folder = cfg["paths"]["results"]
    for name, step in [("predictions.csv", "train"), ("fusion_predictions.csv", "fusion")]:
        if not (folder / name).exists():
            raise FileNotFoundError(f"{folder / name} not found; run `python run.py {step}` first")
    simple, fusion = pd.read_csv(folder / "predictions.csv"), pd.read_csv(folder / "fusion_predictions.csv")
    simple = simple[simple["experiment"].isin(BASELINES)].replace({"experiment": BASELINES})
    fusion["guess"] = (fusion["probability"] > 0.5).astype(int)
    first = simple["experiment"] == "commonest_label"
    table = pd.concat([simple[first], event_label_baseline(posts, cfg), simple[~first], fusion], ignore_index=True)
    table = table[["split", "experiment", "seed", "post_id", "label", "guess"]]
    check_same_posts(table, posts, cfg)
    return table


def check_same_posts(table: pd.DataFrame, posts: pd.DataFrame, cfg: dict) -> None:
    """Models are comparable only if each was tested on exactly the posts of today's splits."""
    truth = posts.set_index("post_id")[cfg["columns"]["target"]]
    if not (table["label"] == table["post_id"].map(truth)).all():
        raise ValueError("Saved predictions have other labels than the data; run `train` and `fusion` again")
    tested = {key: set(ids) for key, ids in table.groupby(["split", "experiment", "seed"])["post_id"]}
    for strategy in cfg["split"]["strategies"]:
        for seed in cfg["seeds"]:
            expected = set(split(posts, cfg, seed, strategy)[2]["post_id"])
            for name in table["experiment"].unique():
                if tested.get((strategy, name, seed)) != expected:
                    raise ValueError(f"'{name}' was not tested on the {strategy} posts of seed {seed}; run it again")


def macro_f1(counts: np.ndarray) -> np.ndarray:
    """Macro F1 from counts whose last axis is: true 0 guess 0, 0/1, 1/0, 1/1."""
    right0, wrong0, wrong1, right1 = np.moveaxis(counts, -1, 0)
    wrong = wrong0 + wrong1
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = [np.nan_to_num(2 * right / (2 * right + wrong)) for right in (right0, right1)]
    return sum(scores) / 2


def pooled_scores(table: pd.DataFrame, posts: pd.DataFrame, cfg: dict) -> tuple[pd.Series, pd.DataFrame]:
    """Pooled macro F1 per (split, model), and the same for many resamples of the stories.

    The score is the mean over the full sets of folds. All models and both splits use the
    same resampled stories, so their differences can be compared too.
    """
    folds = cfg["split"]["folds"]
    if len(cfg["seeds"]) % folds:
        raise ValueError(f"Pooling needs full sets of {folds} seeds")
    story = table["post_id"].map(posts.set_index("post_id")[cfg["columns"]["group"]])
    cells = pd.DataFrame({
        "split": table["split"], "experiment": table["experiment"], "set": table["seed"] // folds,
        "story": story, "cell": 2 * table["label"] + table["guess"],
    })
    counts = cells.groupby(["split", "experiment", "set", "story", "cell"], sort=False).size()
    models = list(cells[["split", "experiment"]].drop_duplicates().itertuples(index=False, name=None))
    sets, stories = sorted(cells["set"].unique()), sorted(story.unique())
    full = pd.MultiIndex.from_tuples(
        [(*m, s, t, c) for m in models for s in sets for t in stories for c in range(4)], names=counts.index.names
    )
    cube = counts.reindex(full, fill_value=0).to_numpy(float).reshape(len(models), len(sets), len(stories), 4)

    rng = np.random.default_rng(0)
    weights = rng.multinomial(len(stories), np.full(len(stories), 1 / len(stories)), size=REPEATS)
    resampled = np.einsum("rt,mstc->rmsc", weights, cube)
    names = pd.MultiIndex.from_tuples(models, names=["split", "experiment"])
    return (
        pd.Series(macro_f1(cube.sum(axis=2)).mean(axis=1), index=names),
        pd.DataFrame(macro_f1(resampled).mean(axis=2), columns=names),
    )


def interval(samples: pd.Series) -> tuple[float, float]:
    return tuple(samples.quantile([0.025, 0.975]))


def story_table(table: pd.DataFrame, posts: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """How often the reference model is right on each story when that story was not in training."""
    event = table[table["split"] == "event"].assign(right=lambda t: t["guess"] == t["label"])
    event["story"] = event["post_id"].map(posts.set_index("post_id")[cfg["columns"]["group"]])
    accuracy = event.pivot_table(index="story", columns="experiment", values="right")
    info = posts.groupby(cfg["columns"]["group"]).agg(
        event_name=("event_name", "first"), posts=("post_id", "size"), fake_share=(cfg["columns"]["target"], "mean")
    )
    return info.join(accuracy[[m for m in (REFERENCE, TUNED, "tfidf_title_comments", "commonest_label") if m in accuracy]]).sort_values("posts", ascending=False).round(3)


def compare(cfg: dict) -> pd.DataFrame:
    posts = load_table(cfg, "posts")
    names = load_table(cfg, "claims").drop_duplicates("event_id").set_index("event_id")["event_name"]
    posts = posts.assign(event_name=posts["event_id"].map(names))
    table = collect_predictions(posts, cfg)
    runs = table.groupby(["split", "experiment", "seed"], sort=False).apply(
        lambda t: pd.Series({
            "test_f1": f1_score(t["label"], t["guess"], average="macro"), "test_accuracy": (t["label"] == t["guess"]).mean(),
        }), include_groups=False,
    ).reset_index()
    pooled, samples = pooled_scores(table, posts, cfg)
    models = list(table["experiment"].unique())
    seed_f1 = runs.pivot_table(index=["split", "seed"], columns="experiment", values="test_f1")

    scores = summarise(runs)
    scores["pooled_f1"] = pooled
    scores[["pooled_low", "pooled_high"]] = [interval(samples[key]) for key in scores.index]

    drops, differences = [], []
    for name in models:
        change = samples["event", name] - samples["random", name]
        drops.append({
            "experiment": name, "seed_mean_change": (seed_f1.loc["event", name] - seed_f1.loc["random", name]).mean(),
            "pooled_change": pooled["event", name] - pooled["random", name], **dict(zip(("low", "high"), interval(change))),
        })
    references = [name for name in (REFERENCE, TUNED) if name in models]
    for model, name, strategy in product(references, models, cfg["split"]["strategies"]):
        if name == model:
            continue
        by_seed = seed_f1.loc[strategy, model] - seed_f1.loc[strategy, name]
        change = samples[strategy, model] - samples[strategy, name]
        differences.append({
            "split": strategy, "model": model, "minus": name, "seed_mean": by_seed.mean(), "seed_std": by_seed.std(),
            "seeds_better": int((by_seed > 0).sum()), "seeds": len(by_seed),
            "pooled": pooled[strategy, model] - pooled[strategy, name], **dict(zip(("low", "high"), interval(change))),
        })
    drops = pd.DataFrame(drops).set_index("experiment").round(3)
    differences = pd.DataFrame(differences).sort_values(["model", "split"], kind="stable", ascending=[True, False]).round(3)
    stories = story_table(table, posts, cfg)

    out = cfg["paths"]["results"]
    scores.round(5).to_csv(out / "comparison.csv")
    drops.to_csv(out / "comparison_drop.csv")
    differences.to_csv(out / "comparison_differences.csv", index=False)
    stories.to_csv(out / "comparison_stories.csv")
    print(f"\nScores\n{scores.round(4).to_string()}\n\nFrom random to event\n{drops.to_string()}")
    print(f"\nKeepUp, and its tuned version, minus each other model\n{differences.to_string(index=False)}\n\nLargest stories, when unseen\n{stories.head(15).to_string()}")
    print(f"\nsaved to {out}")
    return scores
