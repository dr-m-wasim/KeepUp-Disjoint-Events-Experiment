"""How strongly the retrieved evidence supports or contradicts each claim and each post.

The evidence is the premise and the claim or post is the hypothesis. Entailment and
contradiction are kept apart: "neutral" means the evidence does not say, not that it agrees.
Labels are 1 = fake, so contradiction should go with label 1.
"""
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.checks import safe_merge
from src.data import load_evidence, load_table
from src.device import run_model
from src.retrieval import FILE as RETRIEVAL_FILE
from src.retrieval import SAME_ARTICLE, shared_text
from src.sentiment import text_key

MODEL = ("MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7", "b5113eb38ab63efdd7f280f8c144ea8b13f978ce")
MAX_TOKENS = 512  # the model's limit; the longer of evidence and claim is cut first
CLAIM_FILE, POST_FILE = "claim_entailment.csv", "post_entailment.csv"
SCORES = ["entailment", "contradiction"]


def distinct_articles(found: pd.DataFrame, docs: pd.Series, count: int) -> pd.DataFrame:
    """The best `count` documents per claim, leaving out repeats of a better-ranked article."""
    kept = []
    for _, group in found.sort_values("rank").groupby("claim_id", sort=False):
        chosen = []
        for row in group.itertuples():
            text = docs[row.document]
            if all(max(shared_text(text, docs[c]), shared_text(docs[c], text)) < SAME_ARTICLE for c in chosen):
                chosen.append(row.document)
                kept.append(row.Index)
            if len(chosen) == count:
                break
    return found.loc[kept]


def score_pairs(pairs: list[tuple[str, str]], cfg: dict) -> pd.DataFrame:
    """Probabilities of entailment and contradiction for each (evidence, statement) pair."""
    from transformers import AutoModelForSequenceClassification

    def read(output, model):
        column = {name.lower(): i for i, name in model.config.id2label.items()}
        return output.logits.float().softmax(dim=1)[:, [column[s] for s in SCORES]]

    # This model gives wrong numbers in half precision.
    scores = run_model(AutoModelForSequenceClassification, MODEL, pairs, read, cfg, MAX_TOKENS, half=False)
    return pd.DataFrame(scores, columns=SCORES)


def score_statements(statements: pd.DataFrame, evidence: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Highest entailment and highest contradiction over a claim's evidence, for each `key`.

    `statements` has columns key, claim_id and statement.
    """
    pairs = statements.merge(evidence[["claim_id", "passage"]], on="claim_id", how="left")
    if pairs["passage"].isna().any():
        raise ValueError(f"No evidence for claims {pairs[pairs['passage'].isna()]['claim_id'].unique()[:5]}")
    scores = score_pairs(list(zip(pairs["passage"], pairs["statement"])), cfg)
    if scores.isna().any().any():
        raise ValueError("The entailment model returned missing values")
    return scores.groupby(pairs["key"], sort=False).max().reset_index()


def post_key(posts: pd.DataFrame) -> pd.Series:
    """Changes when a post's text or claim changes, so old scores cannot be joined by mistake."""
    return text_key(posts["claim_id"] + "\n" + posts["text"].fillna(""))


def evaluate(scores: pd.DataFrame, labels: pd.Series) -> dict:
    """Call a statement fake when contradiction is higher than entailment. Nothing is fitted."""
    fake = (scores["contradiction"] > scores["entailment"]).astype(int)
    return {
        "accuracy": accuracy_score(labels, fake),
        "macro_f1": f1_score(labels, fake, average="macro"),
        "auc": roc_auc_score(labels, scores["contradiction"] - scores["entailment"]),
        "always_fake_accuracy": labels.mean(),
        "always_fake_macro_f1": f1_score(labels, [1] * len(labels), average="macro"),
        "n": len(labels),
    }


def save_entailment(cfg: dict) -> pd.DataFrame:
    folder = cfg["paths"]["processed"]
    if not (folder / RETRIEVAL_FILE).exists():
        raise FileNotFoundError(f"{folder / RETRIEVAL_FILE} not found; run `python run.py retrieve` first")
    claims, posts = load_table(cfg, "claims"), load_table(cfg, "posts")
    found = pd.read_csv(folder / RETRIEVAL_FILE, keep_default_na=False)
    evidence = distinct_articles(found, load_evidence(cfg), cfg["entailment"]["articles"])

    by_claim = score_statements(claims.rename(columns={"claim": "statement"}).assign(key=claims["claim_id"]), evidence, cfg)
    by_claim = by_claim.rename(columns={"key": "claim_id"})
    posts = posts.assign(key=post_key(posts), statement=posts["text"].fillna(""))
    by_post = score_statements(posts.drop_duplicates("key")[["key", "claim_id", "statement"]], evidence, cfg)

    by_claim.to_csv(folder / CLAIM_FILE, index=False)
    by_post.to_csv(folder / POST_FILE, index=False)
    summary = pd.DataFrame({
        "claims": evaluate(by_claim, claims["claim_label"]),
        "posts": evaluate(safe_merge(posts[["key"]], by_post, on="key", min_match=1.0), posts["label"]),
    }).T
    cfg["paths"]["results"].mkdir(parents=True, exist_ok=True)
    summary.to_csv(cfg["paths"]["results"] / "entailment_summary.csv")
    print(f"\n{summary.round(3).to_string()}\n\nsaved {len(by_claim)} claim and {len(by_post)} post scores to {folder}")
    return summary


def add_entailment(posts: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    folder = cfg["paths"]["processed"]
    for name in (CLAIM_FILE, POST_FILE):
        if not (folder / name).exists():
            raise FileNotFoundError(f"{folder / name} not found; run `python run.py entail` first")
    by_claim = pd.read_csv(folder / CLAIM_FILE).rename(columns={s: f"claim_{s}" for s in SCORES})
    posts = safe_merge(posts, by_claim, on="claim_id", min_match=1.0)
    posts = posts.assign(key=post_key(posts))
    return safe_merge(posts, pd.read_csv(folder / POST_FILE), on="key", min_match=1.0).drop(columns="key")
