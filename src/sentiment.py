"""Multilingual sentiment of post titles, scored once and saved.

The paper used TextBlob, which only understands English. This model was trained on
tweets in several languages. Scores are stored by a hash of the text, so if a title
changes the join fails instead of silently using an old score.
"""
import hashlib
import re

import pandas as pd

from src.checks import safe_merge
from src.device import pick_device

MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
REVISION = "f2f1202b1bdeb07342385c3f807f9c07cd8f5cf8"  # fixed, so results can be repeated
FILE = "title_sentiment.csv"


def text_key(text: pd.Series) -> pd.Series:
    return text.fillna("").map(lambda t: hashlib.md5(t.encode("utf-8")).hexdigest())


def mask_names_and_links(text: str) -> str:
    """The model was trained with user names and links replaced by these markers."""
    return re.sub(r"https?://\S+", "http", re.sub(r"(?<!\w)@\w+", "@user", text))


def score_texts(texts: list[str], cache_dir: str, batch_size: int = 16, device: str = "auto") -> list[float]:
    """P(positive) - P(negative) for each text: -1 is negative, 0 neutral, 1 positive."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = pick_device(device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=cache_dir)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, cache_dir=cache_dir)
    model = model.to(device).eval()
    column = {name.lower(): i for i, name in model.config.id2label.items()}

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: less padding
    scores = [0.0] * len(texts)
    for start in range(0, len(order), batch_size):
        ids = order[start : start + batch_size]
        batch = tokenizer(
            [mask_names_and_links(texts[i]) for i in ids],
            return_tensors="pt", padding=True, truncation=True, max_length=512,
        ).to(device)
        with torch.no_grad():
            p = model(**batch).logits.float().softmax(dim=1).cpu()
        for i, value in zip(ids, (p[:, column["positive"]] - p[:, column["negative"]]).tolist()):
            scores[i] = value
    return scores


def save_title_sentiment(posts: pd.DataFrame, cfg: dict) -> None:
    titles = pd.DataFrame({"text_key": text_key(posts["text"]), "text": posts["text"].fillna("")})
    titles = titles.drop_duplicates("text_key")
    titles["sentiment"] = score_texts(
        titles["text"].tolist(), str(cfg["paths"]["cache"]), cfg["batch_size"], cfg["device"]
    )
    out = cfg["paths"]["processed"] / FILE
    titles[["text_key", "sentiment"]].to_csv(out, index=False)
    print(f"saved {len(titles):,} title scores to {out}")


def add_title_sentiment(posts: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    path = cfg["paths"]["processed"] / FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python run.py features` first")
    posts = posts.assign(text_key=text_key(posts["text"]))
    return safe_merge(posts, pd.read_csv(path), on="text_key", min_match=1.0).drop(columns="text_key")
