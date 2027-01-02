"""Train the final stance model on all posts, save it for real systems, and upload it.

The networks in src/stance.py only measure how good the method is: each leaves some posts
out, and none is kept. The model saved here learns from all of them, so it has no test
score of its own. Its model card quotes the scores of those held-out runs instead.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src import stance, stance_model
from src.data import STANCES, fold_rows, load_table

CARD = """---
base_model: {language_model}
language: [en, ur]
pipeline_tag: text-classification
tags: [stance-detection, misinformation]
---
# Stance of comments on social media posts

Labels a comment on a post as **agree**, **disagree**, **query** or **comment** (none of these).
It is a small network (BiLSTM, BiGRU, attention) on top of the frozen language model `{language_model}`,
which is downloaded automatically (1.1 GB) the first time.

## Use

Download `stance_model.py` from this repository, then `pip install torch transformers safetensors huggingface_hub`.

```python
from stance_model import StancePredictor

model = StancePredictor.load("USER/NAME", revision="COMMIT")  # fix the commit in production
model.predict("text of the post", ["first comment", "second comment"])
model.summarise("text of the post", ["first comment", "second comment"])  # share of each stance
```

Load it once when your service starts, not for every request.

## How well it works

Measured on comments of held-out posts, mean over {seeds} seeds. The published model is trained on all posts, so these
scores describe the method, not this exact file.

{scores}

"random" holds out random posts; "event" holds out whole news stories and is the better guide to new stories.

## Limits

- Trained on {comments:,} comments on {posts:,} posts, mostly Pakistani news in English, Urdu and Roman Urdu. Expect
  lower quality elsewhere.
- It makes many mistakes. Use it to summarise many comments, not to judge a single person's comment.
- It labels reactions. It does not say whether a post is true.
- Probabilities are not calibrated.
"""


def write_card(folder: Path, cfg: dict, comments: int, posts: int) -> None:
    path = cfg["paths"]["results"] / "stance_runs.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; finish `python run.py stance` first, so the card can quote its scores")
    runs = pd.read_csv(path)
    lines = ["| Held out | Macro F1 | Accuracy | Accuracy of always giving the commonest label |", "|---|---|---|---|"]
    for name, g in runs.groupby("split", sort=False):
        lines.append(f"| {name} | {g['macro_f1'].mean():.3f} | {g['accuracy'].mean():.3f} | {g['commonest_label_accuracy'].mean():.3f} |")
    text = CARD.format(
        language_model=stance.MODEL[0], scores="\n".join(lines), seeds=runs["seed"].nunique(), comments=comments, posts=posts
    )
    (folder / "README.md").write_text(text, encoding="utf-8")


def save_model(network, size: int, cfg: dict, folder: Path) -> None:
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in network.state_dict().items()}, folder / stance_model.WEIGHTS_FILE)
    config = {
        "labels": STANCES,
        "language_model": stance.MODEL[0],
        "language_model_revision": stance.MODEL[1],
        "max_post_tokens": stance.MAX_POST,
        "max_comment_tokens": stance.MAX_COMMENT,
        "size": size,
        "hidden": cfg["stance"]["hidden"],
        "dropout": cfg["stance"]["dropout"],
    }
    (folder / stance_model.CONFIG_FILE).write_text(json.dumps(config, indent=2), encoding="utf-8")
    shutil.copy(stance_model.__file__, folder / "stance_model.py")


def export_stance(cfg: dict) -> Path:
    """Train on every post except 1 in `stop_folds` stories, which decide when to stop."""
    posts, comments = load_table(cfg, "posts"), load_table(cfg, "comments")
    folder = cfg["paths"]["models"] / "stance"
    folder.mkdir(parents=True, exist_ok=True)
    write_card(folder, cfg, len(comments), comments["post_id"].nunique())  # first: fails early if scores are missing
    tokens = stance.encode_comments(comments, posts, cfg)
    labels = comments["stance"].map({s: i for i, s in enumerate(STANCES)}).to_numpy()
    keep, stop = fold_rows(posts, cfg, cfg["stance"]["stop_folds"], "event", 0)[0]
    fit_rows, stop_rows = (np.flatnonzero(comments["post_id"].isin(posts["post_id"].iloc[p])) for p in (keep, stop))
    network = stance.train_network(tokens, labels, fit_rows, stop_rows, cfg["stance"], seed=0)
    save_model(network, tokens.vectors.shape[1], cfg, folder)
    print(f"saved the final stance model to {folder}")
    return folder


def publish_stance(cfg: dict, name: str) -> None:
    """Upload the saved model. The repository is private; make it public on the website."""
    from huggingface_hub import HfApi

    folder = cfg["paths"]["models"] / "stance"
    files = [stance_model.CONFIG_FILE, stance_model.WEIGHTS_FILE, "stance_model.py", "README.md"]
    missing = [f for f in files if not (folder / f).exists()]
    if missing:
        raise FileNotFoundError(f"{missing} not in {folder}; run `python run.py export` first")
    card = folder / "README.md"
    card.write_text(card.read_text(encoding="utf-8").replace("USER/NAME", name), encoding="utf-8")
    api = HfApi()
    api.create_repo(name, private=True, exist_ok=True)
    done = api.upload_folder(repo_id=name, folder_path=folder, allow_patterns=files, commit_message="Upload stance model")
    print(f"uploaded to https://huggingface.co/{name}\nfor production use revision {done.oid}")
