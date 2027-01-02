"""Checks that stop the run when data goes wrong silently."""
import pandas as pd


def safe_merge(
    left: pd.DataFrame, right: pd.DataFrame, on: str, min_match: float = 0.95, quiet: bool = False
) -> pd.DataFrame:
    """Left join that fails on duplicate keys, clashing columns or a poor match rate.

    Lower `min_match` only where missing rows are expected.
    """
    if right[on].duplicated().any():
        raise ValueError(f"'{on}' is not unique in the right table; rows would be duplicated")

    clashes = (set(left.columns) & set(right.columns)) - {on}
    if clashes:
        raise ValueError(f"Columns in both tables: {sorted(clashes)}. Rename or drop them first")

    match = left[on].isin(right[on]).mean()
    if not quiet:
        print(f"join on '{on}': {match:.1%} of {len(left)} rows matched")
    if match < min_match:
        raise ValueError(
            f"Only {match:.1%} of rows matched on '{on}' (need {min_match:.0%}). "
            f"Left keys look like {left[on].head(3).tolist()}, "
            f"right keys look like {right[on].head(3).tolist()}"
        )
    return left.merge(right, on=on, how="left")


def check_features(features: pd.DataFrame) -> None:
    """Fail if a column is empty or has one value, so it cannot help any model."""
    dead = [c for c in features.columns if features[c].nunique(dropna=True) <= 1]
    if dead:
        raise ValueError(f"Features with no information (empty or constant): {dead}")
