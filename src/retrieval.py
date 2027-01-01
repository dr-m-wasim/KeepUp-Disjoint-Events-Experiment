"""Find the evidence documents that best match each claim.

Documents are cut into overlapping passages, because most are longer than the models
read well. Every document is scored by its best passage, twice: first by comparing
vectors (fast, all documents), then by a slower model that reads claim and passage
together (only the top documents). Both models are multilingual and nothing is
trained here, so no split is needed.
"""
import hashlib
import json
import re

import numpy as np
import pandas as pd

from src.data import load_evidence, load_table
from src.device import pick_device

EMBEDDER = ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181")  # name, fixed revision
RERANKER = ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e")
MAX_TOKENS = 1024  # room for a 300-word passage, also in Urdu, which needs more tokens per word
SAME_ARTICLE = 0.5  # share of text in common; any value from 0.3 to 0.9 gives the same scores on this data
FILE = "retrieval.csv"


def split_passages(docs: pd.Series, words: int, overlap: int) -> pd.DataFrame:
    """One row per passage: document, text. Empty documents give no passages."""
    if not 0 <= overlap < words:
        raise ValueError(f"overlap ({overlap}) must be at least 0 and smaller than words ({words})")
    rows = []
    for name, text in docs.items():
        tokens = text.split()
        # Stop once the end is reached, so no passage only repeats the one before it.
        for start in range(0, max(len(tokens) - overlap, min(len(tokens), 1)), words - overlap):
            rows.append((name, " ".join(tokens[start : start + words])))
    return pd.DataFrame(rows, columns=["document", "text"])


def _run_model(auto_class, model_id: tuple[str, str], inputs: list, read_output, cfg: dict) -> np.ndarray:
    """Tokenise `inputs` (texts, or pairs of texts), run the model and keep the input order."""
    import torch
    from transformers import AutoTokenizer

    name, revision = model_id
    where = {"revision": revision, "cache_dir": str(cfg["paths"]["cache"])}
    device = pick_device(cfg["device"])
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(name, **where)
    model = auto_class.from_pretrained(name, dtype=dtype, **where).to(device).eval()

    # Similar lengths together: less padding. Longest first: too little memory shows at once.
    order = sorted(range(len(inputs)), key=lambda i: -len("".join(inputs[i])))
    size, outputs = cfg["batch_size"], []
    for n, start in enumerate(range(0, len(order), size)):
        batch = [inputs[i] for i in order[start : start + size]]
        tokens = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOKENS)
        with torch.inference_mode():
            outputs.append(read_output(model(**tokens.to(device))).float().cpu().numpy())
        if n % 100 == 0:
            print(f"  {name}: {start + len(batch):,} of {len(order):,}", flush=True)
    result = np.concatenate(outputs)
    result[order] = result.copy()
    return result


def embed(texts: list[str], cfg: dict) -> np.ndarray:
    """One vector of length 1 per text, so a dot product is the cosine similarity."""
    from torch.nn.functional import normalize
    from transformers import AutoModel

    return _run_model(AutoModel, EMBEDDER, texts, lambda o: normalize(o.last_hidden_state[:, 0].float(), dim=1), cfg)


def rerank_scores(pairs: list[tuple[str, str]], cfg: dict) -> np.ndarray:
    """Relevance from 0 to 1 for each (claim, passage) pair."""
    from transformers import AutoModelForSequenceClassification

    return _run_model(
        AutoModelForSequenceClassification, RERANKER, pairs, lambda o: o.logits[:, 0].float().sigmoid(), cfg
    )


def embed_cached(texts: list[str], cfg: dict) -> np.ndarray:
    """Vectors are stored under a hash of the texts and the model, so a change recomputes them."""
    key = hashlib.md5(json.dumps([EMBEDDER, MAX_TOKENS, texts]).encode("utf-8")).hexdigest()
    path = cfg["paths"]["cache"] / f"passage_vectors_{key}.npy"
    if path.exists():
        print(f"using saved vectors {path.name}")
        return np.load(path)
    vectors = embed(texts, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def retrieve(claims: pd.DataFrame, docs: pd.Series, cfg: dict) -> pd.DataFrame:
    """The top documents per claim: claim_id, rank, document, passage, score, first_rank.

    `first_rank` is the document's place before re-ranking.
    """
    settings = cfg["retrieval"]
    passages = split_passages(docs, settings["passage_words"], settings["passage_overlap"])
    print(f"{len(passages):,} passages from {passages['document'].nunique():,} documents")
    similarity = embed(claims["claim"].tolist(), cfg) @ embed_cached(passages["text"].tolist(), cfg).T

    by_document = passages.groupby("document").indices  # document -> its passage rows
    found = []
    for claim_id, claim, row in zip(claims["claim_id"], claims["claim"], similarity):
        best = pd.Series(row).groupby(passages["document"]).max()
        top = best.sort_values(ascending=False, kind="stable").index[: settings["top_k"]]
        found += [
            (claim_id, claim, document, first_rank, passages["text"].iat[i])
            for first_rank, document in enumerate(top, start=1)
            for i in by_document[document]
        ]
    found = pd.DataFrame(found, columns=["claim_id", "claim", "document", "first_rank", "passage"])
    found["score"] = rerank_scores(list(zip(found["claim"], found["passage"])), cfg)

    # Best passage per document, then best document per claim. Ties keep the first order.
    found = found.sort_values(["score", "first_rank"], ascending=[False, True], kind="stable")
    found = found.drop_duplicates(["claim_id", "document"])
    found["rank"] = found.groupby("claim_id").cumcount() + 1
    order = {c: i for i, c in enumerate(claims["claim_id"])}
    found = found.sort_values(["claim_id", "rank"], key=lambda s: s.map(order) if s.name == "claim_id" else s)
    return found[["claim_id", "rank", "document", "passage", "score", "first_rank"]].reset_index(drop=True)


def plain_words(text: str) -> list[str]:
    return re.sub(r"\W+", " ", text.lower()).split()


def shared_text(article: str, document: str, n: int = 8) -> float:
    """Share of the article's runs of n words that also appear in the document."""
    def runs(text):
        words = plain_words(text)
        return {tuple(words[i : i + n]) for i in range(max(len(words) - n + 1, min(len(words), 1)))}

    wanted = runs(article)
    return len(wanted & runs(document)) / len(wanted) if wanted else 0.0


def evaluate(found: pd.DataFrame, claims: pd.DataFrame, docs: pd.Series) -> pd.DataFrame:
    """MRR and hit rates before and after re-ranking, for two meanings of "correct":

    gold:          the gold document, or one that differs only in capitals, spaces or punctuation
    same article:  also a saved web page that contains most of the gold document's text

    Most gold articles are in the collection a second time as a web page (page_*), so
    "gold" alone counts many right answers as wrong. A claim with no correct document
    in the top, or with an empty gold document, scores 0.
    """
    gold = found["claim_id"].map(claims.set_index("claim_id")["gold_evidence"])
    share = np.array([shared_text(docs[g], docs[d]) for g, d in zip(gold, found["document"])])
    exact = np.array([
        docs[g] != "" and plain_words(docs[g]) == plain_words(docs[d]) for g, d in zip(gold, found["document"])
    ])
    rows = []
    for correct, hit in [("gold", exact), ("same article", exact | (share >= SAME_ARTICLE))]:
        for stage, column in [("first search", "first_rank"), ("re-ranked", "rank")]:
            rank = found[hit].groupby("claim_id")[column].min().reindex(claims["claim_id"])
            rows.append({
                "correct": correct,
                "stage": stage,
                "mrr": (1 / rank).fillna(0).mean(),
                "correct_first": (rank == 1).mean(),
                "correct_in_top": rank.notna().mean(),
                "claims": len(rank),
            })
    return pd.DataFrame(rows).set_index(["correct", "stage"])


def save_retrieval(cfg: dict) -> pd.DataFrame:
    claims, docs = load_table(cfg, "claims"), load_evidence(cfg)
    found = retrieve(claims, docs, cfg)
    found.to_csv(cfg["paths"]["processed"] / FILE, index=False)
    scores = evaluate(found, claims, docs)
    cfg["paths"]["results"].mkdir(parents=True, exist_ok=True)
    scores.to_csv(cfg["paths"]["results"] / "retrieval_summary.csv")
    print(f"\n{scores.round(4).to_string()}\n\nsaved {len(found):,} rows to {cfg['paths']['processed'] / FILE}")
    return scores
