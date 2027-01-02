"""The KeepUp fusion model and its ablations.

Three branches are joined: a CNN and a BiGRU with attention, both reading the token vectors
of a frozen language model, and a small layer for the numeric features. The sizes and training
settings are those of Table 6 in the paper. Unlike the original, the branches read the whole
token sequence, padding is ignored, numeric features are scaled on training data only, and
the best epoch is chosen on validation data.

The tuned version uses the settings that won most often in the nested search of
backup/KeepUp_tuned_model_v4_Final_Adam.ipynb, and the details of that notebook's network,
because the settings were found for it. Both versions are this one network with different
settings; `DEFAULTS` holds what the first version leaves unsaid.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss
from torch import nn
from torch.nn.functional import cross_entropy, relu
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.checks import safe_merge
from src.data import load_table, split
from src.experiment import load_inputs, summarise
from src.features import build_features
from src.models import numeric_steps
from src.stance import MODEL, TokenVectors, encode_inputs, load_tokenizer, mixed_precision
from src.stance_model import join_ids, token_ids

FOLDER = "fusion"
DEFAULTS = {
    "channels": 64, "hidden": 64,
    "max_tokens": 512,
    "layers": 1,               # use the mean of this many last layers of the language model
    "input_norm": False,       # normalise the token vectors, then apply dropout to them
    "joint_dropout": True,     # one more dropout on the joined vector, as in the original
    "weight_decay": 0.0, "label_smoothing": 0.0,
    "clip_gradients": False,
    "stop_on": "f1",           # best epoch: highest validation F1 ("f1") or lowest validation loss ("loss")
}


def text_inputs(tokenizer, posts: pd.DataFrame, comments: pd.DataFrame, kind: str, limit: int = 512) -> list[list[int]]:
    """Token numbers per post. The title comes first, so cutting only ever removes comments."""
    titles = token_ids(tokenizer, posts["text"].fillna("").tolist(), limit - 4)
    if kind == "title":
        return [[tokenizer.bos_token_id, *t, tokenizer.eos_token_id] for t in titles]
    if kind != "title_comments":
        raise ValueError(f"Unknown text '{kind}'; use 'title' or 'title_comments'")
    joined = comments.groupby("post_id")["text"].agg(" ".join).reindex(posts["post_id"]).fillna("")
    replies = token_ids(tokenizer, joined.tolist(), limit - 4)
    return [join_ids(tokenizer, t, r[: limit - 4 - len(t)]) for t, r in zip(titles, replies)]


class FusionNetwork(nn.Module):
    def __init__(self, size: int, n_numeric: int, settings: dict):
        super().__init__()
        settings = DEFAULTS | settings
        channels, hidden = settings["channels"], settings["hidden"]
        self.input_norm = nn.BatchNorm1d(size, affine=False) if settings["input_norm"] else None
        self.joint_dropout = settings["joint_dropout"]
        self.conv1, self.norm1 = nn.Conv1d(size, channels, 3, padding=1), nn.BatchNorm1d(channels)
        self.conv2, self.norm2 = nn.Conv1d(channels, channels // 2, 3, padding=1), nn.BatchNorm1d(channels // 2)
        self.gru = nn.GRU(size, hidden, batch_first=True, bidirectional=True)
        self.attention, self.gru_norm = nn.Linear(2 * hidden, 1), nn.BatchNorm1d(2 * hidden)
        self.numeric = nn.Sequential(nn.Linear(n_numeric, 32), nn.BatchNorm1d(32), nn.ReLU()) if n_numeric else None
        self.dropout = nn.Dropout(settings["dropout"])
        self.output = nn.Linear(channels // 2 + 2 * hidden + (32 if n_numeric else 0), 2)

    @staticmethod
    def convolve(x, real, conv, norm):
        """Convolution and batch norm in which padding counts as zeros and is not averaged in."""
        x = conv(x.transpose(1, 2)).transpose(1, 2)
        out = torch.zeros_like(x)
        out[real] = relu(norm(x[real])).to(x.dtype)
        return out

    def forward(self, x, lengths, numeric):
        real = torch.arange(x.shape[1], device=x.device) < lengths.to(x.device)[:, None]
        x = x * real[:, :, None]
        if self.input_norm is not None:
            scaled = torch.zeros_like(x)
            scaled[real] = self.input_norm(x[real]).to(x.dtype)
            x = self.dropout(scaled)

        cnn = self.convolve(self.convolve(x, real, self.conv1, self.norm1), real, self.conv2, self.norm2)
        cnn = cnn.masked_fill(~real[:, :, None], float("-inf")).amax(dim=1)

        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        states, _ = pad_packed_sequence(self.gru(packed)[0], batch_first=True)
        weights = self.attention(states).masked_fill(~real[:, :, None], float("-inf")).softmax(dim=1)
        gru = self.gru_norm((weights * states).sum(dim=1))

        parts = [self.dropout(cnn), self.dropout(gru)]
        if self.numeric is not None:
            parts.append(self.dropout(self.numeric(numeric)))
        joined = torch.cat(parts, dim=1)
        return self.output(self.dropout(joined) if self.joint_dropout else joined)


def predict(network, tokens: TokenVectors, numeric, rows: np.ndarray) -> np.ndarray:
    """Probability that each post is fake."""
    network.eval()
    parts = []
    with torch.inference_mode(), mixed_precision(tokens.vectors.device):
        for part in torch.as_tensor(rows).split(128):
            x, lengths = tokens.batch(part)
            parts.append(network(x, lengths, numeric[part.to(numeric.device)]).float().softmax(dim=1)[:, 1].cpu())
    return torch.cat(parts).numpy()


def train_network(tokens, numeric, labels: np.ndarray, fit: np.ndarray, val: np.ndarray, settings: dict, seed: int):
    """Train on `fit` and keep the best epoch on `val`. Returns network, its macro F1 on `val`, and epoch."""
    settings = DEFAULTS | settings
    if settings["stop_on"] not in ("f1", "loss"):
        raise ValueError(f"stop_on must be 'f1' or 'loss', not '{settings['stop_on']}'")
    torch.manual_seed(seed)
    device = tokens.vectors.device
    network = FusionNetwork(tokens.vectors.shape[1], numeric.shape[1], settings).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    target = torch.tensor(labels, device=device)
    best, best_f1, best_epoch, best_state = -np.inf, 0.0, 0, None
    for epoch in range(1, settings["max_epochs"] + 1):
        network.train()
        for rows in torch.as_tensor(fit)[torch.randperm(len(fit))].split(settings["batch_size"]):
            if len(rows) == 1:  # batch norm needs at least two
                continue
            x, lengths = tokens.batch(rows)
            rows = rows.to(device)
            with mixed_precision(device):
                loss = cross_entropy(network(x, lengths, numeric[rows]), target[rows], label_smoothing=settings["label_smoothing"])
            optimizer.zero_grad()
            loss.backward()
            if settings["clip_gradients"]:
                nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
        fake = predict(network, tokens, numeric, val)
        f1 = f1_score(labels[val], fake > 0.5, average="macro")
        # Small losses only count as better if they are so by more than noise, as in the notebook.
        score, margin = (f1, 0.0) if settings["stop_on"] == "f1" else (-log_loss(labels[val], fake.astype(float), labels=[0, 1]), 1e-4)
        if score > best + margin:
            best, best_f1, best_epoch = score, f1, epoch
            best_state = {k: v.detach().clone() for k, v in network.state_dict().items()}
        elif epoch - best_epoch == settings["patience"]:
            break
    network.load_state_dict(best_state)
    return network, best_f1, best_epoch


def numeric_table(features: pd.DataFrame | None, fit: np.ndarray, n_posts: int) -> np.ndarray:
    """Gaps filled and values scaled with what the training rows show, and nothing else."""
    if features is None:
        return np.zeros((n_posts, 0), dtype=np.float32)
    return numeric_steps().fit(features.iloc[fit]).transform(features).astype(np.float32)


def run_fusion(cfg: dict) -> pd.DataFrame:
    """Every configuration on every split and seed. Finished ones are kept, so it can be continued."""
    plans = cfg["fusion_experiments"]
    posts, stance = load_inputs(cfg, {g for plan in plans.values() for g in plan["features"]})
    comments = load_table(cfg, "comments")
    target = cfg["columns"]["target"]
    labels = posts[target].to_numpy()
    tokenizer = load_tokenizer(cfg)
    settings_of = {name: cfg[plan.get("settings", "fusion")] for name, plan in plans.items()}
    text_of = {
        name: (plan["text"], *((DEFAULTS | settings_of[name])[k] for k in ("max_tokens", "layers"))) for name, plan in plans.items()
    }
    inputs = {key: text_inputs(tokenizer, posts, comments, key[0], key[1]) for key in set(text_of.values())}
    text_hash = {key: hashlib.md5(json.dumps(ids).encode()).hexdigest() for key, ids in inputs.items()}
    tokens, scores, predictions = {}, [], []

    for strategy in cfg["split"]["strategies"]:
        for seed in cfg["seeds"]:
            table = posts
            if stance:
                table = safe_merge(posts, stance[strategy, seed], on="post_id", min_match=1.0, quiet=True)
            fit, val, test = (posts.index.get_indexer(part.index) for part in split(posts, cfg, seed, strategy))
            began, trained = time.time(), 0
            for name, plan in plans.items():
                settings, text_key = settings_of[name], text_of[name]
                features = build_features(table, plan["features"]) if plan["features"] else None
                content = [MODEL, text_hash[text_key], settings, seed, fit.tolist(), val.tolist(), test.tolist(), labels.tolist(),
                           None if features is None else features.to_json(double_precision=10)]
                key = hashlib.md5(json.dumps(content).encode()).hexdigest()[:12]
                path = cfg["paths"]["processed"] / FOLDER / f"{strategy}_seed{seed}_{name}_{key}.csv"
                if not path.exists():
                    if text_key not in tokens:
                        tokens[text_key] = encode_inputs(inputs[text_key], tokenizer, cfg, layers=text_key[2])
                    text = tokens[text_key]
                    numeric = torch.tensor(numeric_table(features, fit, len(posts)), device=text.vectors.device)
                    network, val_f1, epoch = train_network(text, numeric, labels, fit, val, settings, seed)
                    save_predictions(path, posts["post_id"].to_numpy()[test], labels[test], predict(network, text, numeric, test), val_f1, epoch)
                    trained += 1
                result = pd.read_csv(path)
                guess = result["probability"] > 0.5
                scores.append({
                    "split": strategy, "experiment": name, "seed": seed, "val_f1": result["val_f1"][0], "epoch": result["epoch"][0],
                    "test_f1": f1_score(result["label"], guess, average="macro"),
                    "test_accuracy": accuracy_score(result["label"], guess), "n_test": len(result),
                })
                predictions.append(result[["post_id", "label", "probability"]].assign(split=strategy, experiment=name, seed=seed))
            if trained:
                print(f"{strategy} seed {seed}: {trained} networks in {time.time() - began:.0f} s", flush=True)

    out = cfg["paths"]["results"]
    out.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(scores)
    runs.to_csv(out / "fusion_runs.csv", index=False)
    pd.concat(predictions).to_csv(out / "fusion_predictions.csv", index=False)
    summary = summarise(runs)
    summary.to_csv(out / "fusion_summary.csv")
    print(f"\n{summary.to_string()}\n\nsaved to {out}")
    return summary


def save_predictions(path: Path, post_ids, labels, probabilities, val_f1: float, epoch: int) -> None:
    """Written under another name first, so a stopped run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    pd.DataFrame({"post_id": post_ids, "label": labels, "probability": probabilities, "val_f1": val_f1, "epoch": epoch}).to_csv(part, index=False)
    part.replace(path)
