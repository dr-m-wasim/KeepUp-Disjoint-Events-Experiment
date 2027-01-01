"""The only place where raw data is loaded, cleaned, joined and split.

ADAPT THIS FILE FIRST: change load_raw, the clean_* functions and build_dataset
to fit your own tables.
"""
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from src.checks import safe_merge

STANCES = ["agree", "disagree", "query", "comment"]


def load_raw(cfg: dict) -> dict[str, pd.DataFrame]:
    raw = cfg["paths"]["raw"]
    return {name: pd.read_csv(raw / f"{name}.csv") for name in ("posts", "users", "comments")}


def normalise_labels(labels: pd.Series, allowed: list[str]) -> pd.Series:
    """Lowercase and trim labels, and fail on any unknown value."""
    clean = labels.astype("string").str.strip().str.lower()
    unknown = sorted(set(clean.dropna()) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown labels {unknown}; expected {allowed}")
    return clean


def count_stances(comments: pd.DataFrame) -> pd.DataFrame:
    """One row per post, with a column for each stance count."""
    stance = normalise_labels(comments["stance"], STANCES)
    counts = pd.crosstab(comments["post_id"], stance).reindex(columns=STANCES, fill_value=0)
    counts.columns = [f"stance_{name}" for name in STANCES]
    return counts.reset_index()


def build_dataset(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    posts = tables["posts"].copy()
    posts["text"] = posts["text"].fillna("").str.strip()

    df = safe_merge(posts, tables["users"], on="user_id")
    # Some posts have no comments, so a lower match rate is expected here.
    df = safe_merge(df, count_stances(tables["comments"]), on="post_id", min_match=0.5)
    stance_cols = [f"stance_{name}" for name in STANCES]
    df[stance_cols] = df[stance_cols].fillna(0).astype(int)
    return df


def prepare(cfg: dict) -> pd.DataFrame:
    df = build_dataset(load_raw(cfg))
    if df[cfg["columns"]["target"]].isna().any():
        raise ValueError("Some rows have no target label")
    out = cfg["paths"]["processed"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"saved {len(df)} rows to {out}")
    return df


def split(df: pd.DataFrame, cfg: dict, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return train, validation and test rows.

    With a group column, related rows (e.g. posts about one event) never
    appear in two splits. Without one, the split is stratified by the target.
    """
    target, group = cfg["columns"]["target"], cfg["columns"].get("group")
    val_size, test_size = cfg["split"]["val_size"], cfg["split"]["test_size"]

    def cut(data: pd.DataFrame, size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        if group:
            splitter = GroupShuffleSplit(n_splits=1, test_size=size, random_state=seed)
            keep, held = next(splitter.split(data, groups=data[group]))
            return data.iloc[keep], data.iloc[held]
        return train_test_split(data, test_size=size, random_state=seed, stratify=data[target])

    rest, test = cut(df, test_size)
    train, val = cut(rest, val_size / (1 - test_size))
    return train, val, test
