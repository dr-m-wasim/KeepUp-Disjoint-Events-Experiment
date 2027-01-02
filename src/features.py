"""Feature groups. Each one can be switched on or off in config.yaml.

To add a group, write a function that takes the dataset and returns numeric
columns, and decorate it with @feature_group("name").

Only use values from the same row here. Anything learned from many rows
(scaling, vocabularies, averages) belongs in src/models.py, where it is fitted
on training data only.
"""
from typing import Callable

import numpy as np
import pandas as pd

from src.checks import check_features
from src.data import STANCES

TEXT = "text"  # special group: the raw text column, vectorised in src/models.py
TEXT_COMMENTS = "text_comments"  # the same, for the title followed by all comments
# Account age is counted to this fixed day, not to today, so results can be repeated.
REFERENCE_DATE = pd.Timestamp("2026-01-01")
# The phrase list used by the original notebook.
CLICKBAIT = ["you won't believe", "shocking", "what happened next", "can't miss", "top 10", "reasons why"]
GROUPS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {}


def feature_group(name: str):
    def register(func):
        GROUPS[name] = func
        return func

    return register


@feature_group("title")
def title(df: pd.DataFrame) -> pd.DataFrame:
    lower = df["text"].fillna("").str.lower().str.replace("\u2019", "'")
    return pd.DataFrame({
        "words": np.log1p(lower.str.split().str.len()),
        "sentiment": df["sentiment"],
        "clickbait": lower.map(lambda t: any(p in t for p in CLICKBAIT)).astype(int),
    })


@feature_group("engagement")
def engagement(df: pd.DataFrame) -> pd.DataFrame:
    """Likes and comments, as in the paper's model. Views, shares and reposts are
    left out there too: about half or more are missing."""
    return np.log1p(df[["likes", "comments"]])


@feature_group("stance")
def stance(df: pd.DataFrame) -> pd.DataFrame:
    """Predicted share of each stance. These differ per split and seed: see src/stance.py."""
    return df[[f"stance_{s}" for s in STANCES]].assign(total=np.log1p(df["stance_total"]))


@feature_group("human_stance")
def human_stance(df: pd.DataFrame) -> pd.DataFrame:
    """Upper limit only: the same shares from human labels, which a real system would not have."""
    return df[[f"human_{s}" for s in STANCES]].assign(total=np.log1p(df["stance_total"]))


@feature_group("user")
def user(df: pd.DataFrame) -> pd.DataFrame:
    # An account cannot post before it exists, so such joining dates are wrong.
    joined = df["joined_at"].mask(df["joined_at"] > df["posted_at"])
    return pd.DataFrame({
        "followers": np.log1p(df["followers"]),
        "followings": np.log1p(df["followings"]),
        "verified": df["verified"],
        "account_days": (REFERENCE_DATE - joined).dt.days,
    })


@feature_group("entailment")
def entailment(df: pd.DataFrame) -> pd.DataFrame:
    """How far the evidence supports or contradicts the post's own text."""
    return df[["entailment", "contradiction"]]


@feature_group("claim_entailment")
def claim_entailment(df: pd.DataFrame) -> pd.DataFrame:
    """The same for the event's claim. All posts of an event share these values, so on the
    random split they can tell a model which event a post belongs to."""
    return df[["claim_entailment", "claim_contradiction"]]


def build_features(df: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    unknown = set(groups) - set(GROUPS) - {TEXT, TEXT_COMMENTS}
    if unknown:
        raise ValueError(f"Unknown feature groups {sorted(unknown)}; available: {[TEXT, TEXT_COMMENTS, *GROUPS]}")
    if TEXT in groups and TEXT_COMMENTS in groups:
        raise ValueError("Use either 'text' or 'text_comments': the second contains the first")
    parts = [GROUPS[g](df).add_prefix(f"{g}__") for g in groups if g in GROUPS]
    if TEXT in groups:
        parts.append(df[[TEXT]].fillna(""))
    if TEXT_COMMENTS in groups:
        parts.append(df[[TEXT_COMMENTS]].set_axis([TEXT], axis=1))
    features = pd.concat(parts, axis=1)
    check_features(features)
    return features
