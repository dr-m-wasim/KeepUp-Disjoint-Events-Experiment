"""Synthetic data so the template runs straight away. Delete once you add your own."""
from pathlib import Path

import numpy as np
import pandas as pd


def make_sample_data(folder: Path, n_posts: int = 600, seed: int = 0) -> None:
    folder = Path(folder)
    existing = [n for n in ("posts", "users", "comments") if (folder / f"{n}.csv").exists()]
    if existing:
        raise FileExistsError(f"{folder} already has {existing}; not overwriting your data")

    rng = np.random.default_rng(seed)
    n_events, n_users = n_posts // 5, n_posts // 3
    label = rng.integers(0, 2, n_posts)  # 1 = fake, 0 = real
    words = {
        0: ["report", "official", "statement", "confirmed", "today", "news"],
        1: ["shocking", "secret", "exposed", "viral", "today", "news"],
    }
    other = np.where(rng.random(n_posts) < 0.35, 1 - label, label)  # noise
    posts = pd.DataFrame(
        {
            "post_id": [f"p{i}" for i in range(n_posts)],
            "event_id": [f"e{i}" for i in rng.integers(0, n_events, n_posts)],
            "user_id": [f"u{i}" for i in rng.integers(0, n_users, n_posts)],
            "text": [" ".join(rng.choice(words[k], 6)) for k in other],
            "likes": rng.lognormal(3 + 0.3 * label, 1).astype(int),
            "shares": rng.lognormal(2 + 0.3 * label, 1).astype(int),
            "label": label,
        }
    )
    users = pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(n_users)],
            "followers": rng.lognormal(6, 2, n_users).astype(int),
            "verified": rng.integers(0, 2, n_users),
        }
    )
    # Mixed-case labels on purpose: src/data.py has to clean them.
    stances = np.array(["agree", "Agree", "disagree", "Disagree ", "query", "comment"])
    chance = {0: [0.2, 0.2, 0.1, 0.1, 0.1, 0.3], 1: [0.13, 0.13, 0.17, 0.17, 0.1, 0.3]}
    pick = rng.integers(0, n_posts, n_posts * 5)
    comments = pd.DataFrame(
        {
            "post_id": posts["post_id"].to_numpy()[pick],
            "stance": [rng.choice(stances, p=chance[label[i]]) for i in pick],
        }
    )

    folder.mkdir(parents=True, exist_ok=True)
    for name, table in {"posts": posts, "users": users, "comments": comments}.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    print(f"synthetic sample data written to {folder}")
