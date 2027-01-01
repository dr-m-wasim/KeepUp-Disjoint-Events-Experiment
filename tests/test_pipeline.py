import pandas as pd
import pytest

from src.checks import check_features, safe_merge
from src.config import load_config
from src.data import normalise_labels, prepare, split
from src.experiment import run_experiments
from src.sample_data import make_sample_data


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config("config.yaml")
    cfg["paths"] = {
        "raw": tmp_path / "raw",
        "processed": tmp_path / "dataset.csv",
        "results": tmp_path / "results",
    }
    cfg["seeds"] = [0, 1]
    make_sample_data(cfg["paths"]["raw"], n_posts=200)
    return cfg


def test_merge_fails_when_keys_do_not_match():
    left = pd.DataFrame({"id": ["eid1", "eid2"]})
    right = pd.DataFrame({"id": ["c1", "c2"], "score": [0.1, 0.9]})
    with pytest.raises(ValueError, match="matched"):
        safe_merge(left, right, on="id")


def test_merge_fails_on_duplicate_keys():
    left = pd.DataFrame({"id": [1]})
    right = pd.DataFrame({"id": [1, 1], "score": [0.1, 0.9]})
    with pytest.raises(ValueError, match="not unique"):
        safe_merge(left, right, on="id")


def test_labels_are_normalised_and_unknown_ones_fail():
    labels = normalise_labels(pd.Series(["Agree", " agree "]), ["agree"])
    assert labels.tolist() == ["agree", "agree"]
    with pytest.raises(ValueError, match="Unknown"):
        normalise_labels(pd.Series(["agre"]), ["agree"])


def test_constant_feature_fails():
    with pytest.raises(ValueError, match="no information"):
        check_features(pd.DataFrame({"dead": [0, 0, 0]}))


@pytest.mark.parametrize("group", ["event_id", None])
def test_splits_do_not_overlap(cfg, group):
    cfg["columns"]["group"] = group
    df = prepare(cfg)
    parts = split(df, cfg, seed=0)
    assert sum(len(p) for p in parts) == len(df)
    key = group or "post_id"
    train, val, test = (set(p[key]) for p in parts)
    assert not (train & val or train & test or val & test)


def test_full_run(cfg):
    prepare(cfg)
    summary = run_experiments(cfg)
    assert set(summary.index) == {*cfg["experiments"], "majority_baseline"}
    assert (cfg["paths"]["results"] / "runs.csv").exists()
