"""Label comments agree / disagree / query / comment, and summarise them per post.

A frozen language model turns each post + comment into token vectors, once. A small
network (BiLSTM, BiGRU, attention) is then trained on them for every split and seed.

The rule that matters: a post's stance always comes from a network that never saw that
post's comments. Validation and test posts are scored by a network trained on the
training posts. Training posts are scored out of fold, by networks trained on the other
training posts; otherwise their features would look cleaner than those of test posts.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.checks import safe_merge
from src.data import STANCES, fold_rows, load_table, split
from src.device import pick_device

MODEL = ("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089")
MAX_POST, MAX_COMMENT = 128, 128  # tokens; each is cut on its own, so a long post never removes the comment
FOLDER = "stance"


class TokenVectors:
    """Token vectors of every comment, end to end in one 16-bit tensor on the device."""

    def __init__(self, vectors, lengths):
        import torch

        self.vectors, self.lengths = vectors, torch.as_tensor(lengths)
        self.starts = (self.lengths.cumsum(0) - self.lengths).to(vectors.device)

    def batch(self, rows):
        """Padded vectors and true lengths for some comments."""
        import torch

        lengths = self.lengths[rows]
        places = torch.arange(int(lengths.max()), device=self.vectors.device)
        index = self.starts[rows.to(self.vectors.device)][:, None] + places
        return self.vectors[index.clamp(max=len(self.vectors) - 1)].float(), lengths


def load_tokenizer(cfg: dict):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL[0], revision=MODEL[1], cache_dir=str(cfg["paths"]["cache"]))


def encode_inputs(inputs: list[list[int]], tokenizer, cfg: dict, layers: int = 1) -> TokenVectors:
    """Run the frozen language model once over ready-made lists of token numbers.
    The vectors are the mean of its last `layers` layers."""
    import torch
    from transformers import AutoModel

    device = pick_device(cfg["device"])
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModel.from_pretrained(MODEL[0], revision=MODEL[1], cache_dir=str(cfg["paths"]["cache"]), dtype=dtype)
    model = model.to(device).eval()
    lengths = np.array([len(i) for i in inputs])
    starts = np.cumsum(lengths) - lengths
    vectors = torch.empty((int(lengths.sum()), model.config.hidden_size), dtype=torch.float16, device=device)
    order = np.argsort(-lengths, kind="stable")
    for at in range(0, len(order), 128):
        ids = order[at : at + 128]
        batch = tokenizer.pad({"input_ids": [inputs[i] for i in ids]}, return_tensors="pt").to(device)
        with torch.inference_mode():
            if layers == 1:
                hidden = model(**batch).last_hidden_state
            else:
                hidden = torch.stack(model(**batch, output_hidden_states=True).hidden_states[-layers:]).mean(dim=0)
        for row, i in enumerate(ids):
            vectors[starts[i] : starts[i] + lengths[i]] = hidden[row, : lengths[i]]
    print(f"encoded {len(inputs):,} texts, {vectors.nbytes / 2**30:.1f} GB")
    return TokenVectors(vectors, lengths)


def encode_comments(comments: pd.DataFrame, posts: pd.DataFrame, cfg: dict) -> TokenVectors:
    from src.stance_model import join_ids, token_ids

    tokenizer = load_tokenizer(cfg)
    post_ids = dict(zip(posts["post_id"], token_ids(tokenizer, posts["text"].fillna("").tolist(), MAX_POST)))
    inputs = [
        join_ids(tokenizer, post_ids[p], c)
        for p, c in zip(comments["post_id"], token_ids(tokenizer, comments["text"].tolist(), MAX_COMMENT))
    ]
    return encode_inputs(inputs, tokenizer, cfg)


def mixed_precision(device):
    """Faster arithmetic on the GPU. The weights stay in full precision."""
    import torch

    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


def shuffled_batches(rows, lengths, size: int) -> list:
    """Random batches of comments with similar lengths, in random order.

    Recurrent layers work token by token, so one long comment slows a whole batch. Rows are
    shuffled first and sorted only within groups of 20 batches, so batches differ every epoch.
    """
    import torch

    batches = []
    for group in rows[torch.randperm(len(rows))].split(20 * size):
        batches += group[lengths[group].argsort()].split(size)
    return [batches[i] for i in torch.randperm(len(batches))]


def predict(network, tokens: TokenVectors, rows: np.ndarray) -> np.ndarray:
    """Probability of each stance for the given comments."""
    import torch

    network.eval()
    order = np.argsort(tokens.lengths.numpy()[rows], kind="stable")  # similar lengths together
    result = np.empty((len(rows), len(STANCES)), dtype=np.float32)
    with torch.inference_mode(), mixed_precision(tokens.vectors.device):
        for at in range(0, len(rows), 512):
            part = order[at : at + 512]
            x, lengths = tokens.batch(torch.as_tensor(rows[part]))
            result[part] = network(x, lengths).float().softmax(dim=1).cpu().numpy()
    return result


def train_network(tokens: TokenVectors, labels: np.ndarray, fit: np.ndarray, stop: np.ndarray, settings: dict, seed: int):
    """Train on the `fit` comments and keep the epoch with the best macro F1 on `stop`."""
    import torch

    from src.stance_model import StanceNetwork

    torch.manual_seed(seed)
    device = tokens.vectors.device
    network = StanceNetwork(
        tokens.vectors.shape[1], settings["hidden"], settings["dropout"], len(STANCES)
    ).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=settings["learning_rate"])
    target = torch.tensor(labels, device=device)
    best_f1, best_state, waited = -1.0, None, 0
    for _ in range(settings["max_epochs"]):
        network.train()
        for rows in shuffled_batches(torch.as_tensor(fit), tokens.lengths, settings["batch_size"]):
            x, lengths = tokens.batch(rows)
            with mixed_precision(device):
                loss = torch.nn.functional.cross_entropy(network(x, lengths), target[rows.to(device)])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
        f1 = f1_score(labels[stop], predict(network, tokens, stop).argmax(axis=1), average="macro")
        if f1 > best_f1:
            best_f1, waited = f1, 0
            best_state = {k: v.detach().clone() for k, v in network.state_dict().items()}
        else:
            waited += 1
            if waited == settings["patience"]:
                break
    network.load_state_dict(best_state)
    return network


def out_of_fold(posts: pd.DataFrame, comments: pd.DataFrame, fit_predict, cfg: dict, seed: int, strategy: str) -> np.ndarray:
    """Stance probabilities for every comment, each from a network that never saw its post.

    `fit_predict(train_posts, held_ids)` trains on the comments of `train_posts` and returns
    (rows, probabilities) for the comments of the posts in `held_ids`.
    """
    train, val, test = split(posts, cfg, seed, strategy)
    result = np.full((len(comments), len(STANCES)), np.nan, dtype=np.float32)
    plans = [(train, pd.concat([val, test]))]
    plans += [
        (train.iloc[keep], train.iloc[held])
        for keep, held in fold_rows(train, cfg, cfg["stance"]["inner_folds"], strategy, seed)
    ]
    for train_posts, held_posts in plans:
        rows, probabilities = fit_predict(train_posts, held_posts["post_id"])
        if not np.isnan(result[rows]).all():
            raise ValueError("A comment was scored twice")
        result[rows] = probabilities
    if np.isnan(result).any():
        raise ValueError("Some comments were never scored")
    return result


def post_features(comments: pd.DataFrame, probabilities: np.ndarray, posts: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Expected share of each stance per post. Posts without comments have no shares: they stay missing."""
    shares = pd.DataFrame(probabilities, columns=[f"{prefix}_{s}" for s in STANCES])
    shares = shares.groupby(comments["post_id"].to_numpy()).mean().reindex(posts["post_id"])
    return shares.rename_axis("post_id").reset_index()


def add_comment_totals(posts: pd.DataFrame, comments: pd.DataFrame) -> pd.DataFrame:
    """Add the number of labelled comments, and the human stance shares for the upper-limit comparison."""
    human = np.stack([(comments["stance"] == s).to_numpy(dtype=float) for s in STANCES], axis=1)
    posts = posts.assign(stance_total=posts["post_id"].map(comments["post_id"].value_counts()).fillna(0))
    return safe_merge(posts, post_features(comments, human, posts, "human"), on="post_id", min_match=1.0)


def feature_path(posts: pd.DataFrame, comments: pd.DataFrame, cfg: dict, seed: int, strategy: str) -> Path:
    """The name holds a hash of the data, split and settings, so old results are never reused by mistake."""
    parts = split(posts, cfg, seed, strategy)
    content = [
        MODEL, MAX_POST, MAX_COMMENT, cfg["stance"], [p["post_id"].tolist() for p in parts],
        posts[[cfg["columns"]["group"], cfg["columns"]["target"]]].values.tolist(), posts["text"].fillna("").tolist(),
        comments[["post_id", "text", "stance"]].values.tolist(),
    ]
    key = hashlib.md5(json.dumps(content).encode("utf-8")).hexdigest()[:12]
    return cfg["paths"]["processed"] / FOLDER / f"{strategy}_seed{seed}_{key}.csv"


def load_stance(posts: pd.DataFrame, comments: pd.DataFrame, cfg: dict, seed: int, strategy: str) -> pd.DataFrame:
    path = feature_path(posts, comments, cfg, seed, strategy)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python run.py stance` first")
    return pd.read_csv(path)


def save_stance(cfg: dict) -> pd.DataFrame:
    """Score every split and seed. Finished ones are kept, so an interrupted run can continue."""
    posts, comments = load_table(cfg, "posts"), load_table(cfg, "comments")
    settings = cfg["stance"]
    labels = comments["stance"].map({s: i for i, s in enumerate(STANCES)}).to_numpy()
    comment_posts = comments["post_id"].to_numpy()
    jobs = [(strategy, seed) for strategy in cfg["split"]["strategies"] for seed in cfg["seeds"]]
    paths = {job: feature_path(posts, comments, cfg, job[1], job[0]) for job in jobs}
    tokens = None
    for (strategy, seed), path in paths.items():
        if path.with_suffix(".json").exists():
            continue
        if tokens is None:
            tokens = encode_comments(comments, posts, cfg)
        began = time.time()

        def fit_predict(train_posts, held_ids):
            keep, stop = fold_rows(train_posts, cfg, settings["stop_folds"], strategy, seed)[0]
            fit_rows, stop_rows = (
                np.flatnonzero(np.isin(comment_posts, train_posts["post_id"].iloc[part])) for part in (keep, stop)
            )
            held_rows = np.flatnonzero(np.isin(comment_posts, held_ids))
            network = train_network(tokens, labels, fit_rows, stop_rows, settings, seed)
            return held_rows, predict(network, tokens, held_rows)

        probabilities = out_of_fold(posts, comments, fit_predict, cfg, seed, strategy)
        test = np.isin(comment_posts, split(posts, cfg, seed, strategy)[2]["post_id"])
        guess = probabilities.argmax(axis=1)
        each = f1_score(labels[test], guess[test], average=None, labels=range(len(STANCES)))
        score = {
            "split": strategy,
            "seed": seed,
            "macro_f1": f1_score(labels[test], guess[test], average="macro"),
            "accuracy": accuracy_score(labels[test], guess[test]),
            "commonest_label_accuracy": (labels[test] == np.bincount(labels[~test]).argmax()).mean(),
            **{f"f1_{s}": f for s, f in zip(STANCES, each)},
            "n_test": int(test.sum()),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        post_features(comments, probabilities, posts, "stance").to_csv(path, index=False)
        path.with_suffix(".json").write_text(json.dumps(score), encoding="utf-8")  # last: marks the job as done
        print(
            f"{strategy} seed {seed}: macro F1 {score['macro_f1']:.3f}, accuracy {score['accuracy']:.3f}, "
            f"{time.time() - began:.0f} s", flush=True,
        )

    runs = pd.DataFrame([json.loads(p.with_suffix(".json").read_text(encoding="utf-8")) for p in paths.values()])
    summary = runs.drop(columns=["seed", "n_test"]).groupby("split", sort=False).agg(["mean", "std"]).round(3)
    summary.columns = ["_".join(c) for c in summary.columns]
    cfg["paths"]["results"].mkdir(parents=True, exist_ok=True)
    runs.to_csv(cfg["paths"]["results"] / "stance_runs.csv", index=False)
    summary.to_csv(cfg["paths"]["results"] / "stance_summary.csv")
    print(f"\n{summary.T.to_string()}")
    return summary
