# Research project template

A small starting point for classification research with text and tabular data.

## Quick start

Needs Python 3.10 or newer. Run these from this folder:

```
pip install -r requirements.txt
python run.py sample     # synthetic example data
python run.py all        # clean, join, train, evaluate
pytest                   # run the checks
```

Results are saved in `results/`:

- `summary.csv`: mean and spread for each experiment
- `runs.csv`: every seed
- `run_info.json`: settings and versions used

The sample data is synthetic, so its scores mean nothing.

## Layout

| File | What it does | When to edit |
|---|---|---|
| `config.yaml` | Paths, seeds, models, experiments | To try something new |
| `src/data.py` | Load, clean, join, split | First, to fit your data |
| `src/features.py` | Feature groups | To add features |
| `src/models.py` | Models and preprocessing | To add models |
| `src/checks.py` | Join and feature checks | Rarely |
| `src/experiment.py` | Training loop and results | To add metrics |
| `src/sample_data.py` | Synthetic data | Delete when done |
| `tests/` | Automatic tests | When you add code |

Put exploration and plotting notebooks in a `notebooks/` folder.

## Use your own data

1. Delete the sample CSVs and put your files in `data/raw/`. Never edit them by hand.
2. Change `load_raw` and `build_dataset` in `src/data.py`. Use `safe_merge` for every join.
3. Set `target` and `group` in `config.yaml`.
4. Change the feature groups in `src/features.py` to use your columns.
5. Run `python run.py all`.

The tests use the sample data, so update them when you change `src/data.py`.

## Add a feature group

```python
@feature_group("title")
def title(df):
    return pd.DataFrame({"length": df["text"].str.len()})
```

Then add `title` to an experiment in `config.yaml`.

## Add an ablation

Add one line under `experiments` in `config.yaml`:

```yaml
  no_engagement: [text, stance, user]
```

## Before publishing

- Save exact package versions: `pip freeze > requirements-lock.txt`
- Report the mean and spread across seeds, not the best run
- Compare against `majority_baseline`
- Don't change the model after looking at test scores
