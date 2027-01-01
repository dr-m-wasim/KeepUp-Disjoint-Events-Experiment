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

TEXT = "text"  # special group: the raw text column, vectorised in src/models.py
GROUPS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {}


def feature_group(name: str):
    def register(func):
        GROUPS[name] = func
        return func

    return register


@feature_group("engagement")
def engagement(df: pd.DataFrame) -> pd.DataFrame:
    return np.log1p(df[["likes", "shares"]])


@feature_group("stance")
def stance(df: pd.DataFrame) -> pd.DataFrame:
    counts = df[["stance_agree", "stance_disagree", "stance_query", "stance_comment"]]
    shares = counts.div(counts.sum(axis=1).clip(lower=1), axis=0)
    return shares.assign(total=np.log1p(counts.sum(axis=1)))


@feature_group("user")
def user(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {"followers": np.log1p(df["followers"]), "verified": df["verified"].astype(int)}
    )


def build_features(df: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    unknown = set(groups) - set(GROUPS) - {TEXT}
    if unknown:
        raise ValueError(f"Unknown feature groups {sorted(unknown)}; available: {[TEXT, *GROUPS]}")
    parts = [GROUPS[g](df).add_prefix(f"{g}__") for g in groups if g != TEXT]
    if TEXT in groups:
        parts.append(df[[TEXT]].fillna(""))
    features = pd.concat(parts, axis=1)
    check_features(features)
    return features
