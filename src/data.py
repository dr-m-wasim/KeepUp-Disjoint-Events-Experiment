"""The only place where raw data is loaded, cleaned, joined and split.

Tables after `prepare`:
  posts     one row per post, with its author's details, event and story
  comments  one row per usable comment: comment_id, post_id, text, stance
  claims    one row per claim, with its event, story and gold evidence name

Labels are 1 = fake, 0 = true, for posts and claims alike.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.checks import safe_merge
from src.cleaning import clean_platform, normalise_labels, parse_count, parse_date, repair_text

WORKBOOK = "keepup.xlsx"
STANCES = ["agree", "disagree", "query", "comment"]
POST_COUNTS = {
    "likescount": "likes", "commentscount": "comments", "views": "views",
    "shares": "shares", "reposts": "reposts",
}
USER_COUNTS = {"followers": "followers", "followings": "followings", "posts count": "user_posts"}
VERIFIED = "is user verified(0 verified, 1 unverified)"


def load_raw(cfg: dict) -> dict[str, pd.DataFrame]:
    with pd.ExcelFile(cfg["paths"]["raw"] / WORKBOOK) as book:
        return {
            "claims": pd.read_excel(book, sheet_name="Events"),
            "posts": pd.read_excel(book, sheet_name="post features"),
            "users": pd.read_excel(book, sheet_name="user features"),
            # Only empty cells are missing here: "null" or "NA" can be a real comment.
            "comments": pd.read_excel(book, sheet_name="comments", keep_default_na=False, na_values=[""]),
        }


def load_evidence(cfg: dict) -> pd.Series:
    """Evidence text indexed by document name ('g1', 'page_40', ...)."""
    files = sorted((cfg["paths"]["raw"] / "evidence").glob("*.txt"))
    with ThreadPoolExecutor(16) as pool:
        texts = pool.map(lambda f: f.read_text(encoding="utf-8").strip(), files)
        return pd.Series(list(texts), index=[f.stem for f in files], name="text", dtype="object")


def load_stories(path: Path, event_ids: pd.Series) -> dict[str, str]:
    """Map every event ID to its story. Unlisted events are their own story."""
    groups = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    listed = [e for ids in groups.values() for e in ids]
    twice = sorted({e for e in listed if listed.count(e) > 1})
    unknown = sorted(set(listed) - set(event_ids))
    if twice or unknown:
        raise ValueError(f"Story file problems: listed twice {twice}, unknown {unknown}")
    return {e: e for e in event_ids} | {e: story for story, ids in groups.items() for e in ids}


def binary_labels(labels: pd.Series) -> pd.Series:
    if not labels.isin([0, 1]).all():
        raise ValueError(f"Labels must be 0 or 1; found {labels[~labels.isin([0, 1])].unique()[:5]}")
    return labels.astype(int)


def clean_claims(raw: pd.DataFrame, stories: dict[str, str]) -> pd.DataFrame:
    event = raw["Event-id"].str.strip()
    return pd.DataFrame({
        "claim_id": raw["claim-id"].str.strip(),
        "event_id": event,
        "story_id": event.map(stories),
        "event_name": raw["Event Name"].str.strip(),
        "claim": raw["claim"].map(repair_text).str.strip(),
        "category": raw["claim-category"].str.strip().str.lower(),
        "gold_evidence": raw["claim-goldevidence"].str.strip(),
        "claim_label": binary_labels(raw["label (1:Fake)"]),
    })


def clean_posts(raw: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "post_id": raw["post-id"].astype(int),
        "event_id": raw["Event-id"].str.strip(),
        "platform": raw["platform"].map(clean_platform),
        "text": raw["post-title"].fillna("").astype(str).map(repair_text).str.strip(),
        "posted_at": raw["timestamp"].map(parse_date),
        **{new: raw[old].map(parse_count) for old, new in POST_COUNTS.items()},
        "label": binary_labels(raw["post-label"]),
    })


def clean_users(raw: pd.DataFrame) -> pd.DataFrame:
    """Author details per post. Names and profile links are left out on purpose."""
    return pd.DataFrame({
        "post_id": raw["post-id"].astype(int),
        **{new: raw[old].map(parse_count) for old, new in USER_COUNTS.items()},
        "verified": 1 - raw[VERIFIED],  # the sheet stores 0 = verified; missing stays missing
        "joined_at": raw["joining date"].map(parse_date),
    })


def clean_comments(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep comments that have a post, a text and a stance, whatever the label's capitals."""
    raw = raw.dropna(subset=["post-id", "commenttext", "comment label"])
    df = pd.DataFrame({
        "comment_id": raw.index,
        "post_id": raw["post-id"].astype(int),
        "text": raw["commenttext"].astype(str).map(repair_text).str.strip(),
        "stance": normalise_labels(raw["comment label"], STANCES),
    })
    return df[df["text"] != ""].reset_index(drop=True)


def check_stories_do_not_share_posts(posts: pd.DataFrame) -> None:
    """The same post text in two stories would leak across the event-disjoint split."""
    stories = posts[posts["text"] != ""].groupby("text")["story_id"].unique()
    shared = sorted({tuple(sorted(s)) for s in stories if len(s) > 1})
    if shared:
        raise ValueError(f"Stories with an identical post; merge them in stories.yaml: {shared}")


def build_tables(raw: dict[str, pd.DataFrame], stories: dict[str, str]) -> dict[str, pd.DataFrame]:
    claims = clean_claims(raw["claims"], stories)
    event_cols = claims[["event_id", "story_id", "claim_id"]]
    posts = safe_merge(clean_posts(raw["posts"]), event_cols, on="event_id", min_match=1.0)
    posts = safe_merge(posts, clean_users(raw["users"]), on="post_id", min_match=1.0)
    comments = clean_comments(raw["comments"])

    if posts["post_id"].duplicated().any():
        raise ValueError("post_id is not unique")
    if not comments["post_id"].isin(posts["post_id"]).all():
        raise ValueError("Some comments belong to unknown posts")
    check_stories_do_not_share_posts(posts)
    return {"posts": posts, "comments": comments, "claims": claims}


def prepare(cfg: dict) -> dict[str, pd.DataFrame]:
    raw = load_raw(cfg)
    stories = load_stories(cfg["paths"]["stories"], raw["claims"]["Event-id"].str.strip())
    tables = build_tables(raw, stories)
    out = cfg["paths"]["processed"]
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"saved {len(table):,} rows to {out / name}.csv")
    return tables


def load_table(cfg: dict, name: str) -> pd.DataFrame:
    """Read a processed table. Only empty cells count as missing, so a comment
    that says 'null' or 'NA' stays a comment."""
    df = pd.read_csv(cfg["paths"]["processed"] / f"{name}.csv", keep_default_na=False, na_values=[""])
    for col in ("posted_at", "joined_at"):
        if col in df:
            df[col] = pd.to_datetime(df[col])
    return df


def fold_rows(data: pd.DataFrame, cfg: dict, k: int, strategy: str, random_state: int) -> list:
    """k pairs of (keep, held) row positions. "event" keeps whole stories together."""
    if strategy not in ("random", "event"):
        raise ValueError(f"Unknown split strategy '{strategy}'; use 'random' or 'event'")
    kind = StratifiedGroupKFold if strategy == "event" else StratifiedKFold
    groups = data[cfg["columns"]["group"]] if strategy == "event" else None
    splitter = kind(k, shuffle=True, random_state=random_state)
    return list(splitter.split(data, data[cfg["columns"]["target"]], groups))


def split(df: pd.DataFrame, cfg: dict, seed: int, strategy: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return train, validation and test rows.

    strategy "random": posts are split at random, as in the paper.
    strategy "event":  whole stories are kept together, so test stories are unseen.

    With k folds, seeds 0..k-1 test every post exactly once; seeds k..2k-1 do the
    same with a new shuffle, and so on.
    """
    folds = cfg["split"]["folds"]

    def cut(data: pd.DataFrame, k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        keep, held = fold_rows(data, cfg, k, strategy, seed // folds)[seed % k]
        return data.iloc[keep], data.iloc[held]

    rest, test = cut(df, folds)
    train, val = cut(rest, folds - 1)
    return train, val, test
