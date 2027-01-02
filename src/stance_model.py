"""The stance model, ready to use in another program.

This file needs only torch, transformers, safetensors and huggingface_hub, and nothing else
from this project. It is copied next to the trained weights, so that folder (or its copy on
Hugging Face) is all a real system needs:

    from stance_model import StancePredictor
    model = StancePredictor.load("path/to/folder")      # or "user/name" on Hugging Face
    model.predict("text of the post", ["first comment", "second comment"])
"""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

CONFIG_FILE, WEIGHTS_FILE = "config.json", "model.safetensors"


class StanceNetwork(nn.Module):
    """BiLSTM, BiGRU and attention on the token vectors of a frozen language model."""

    def __init__(self, size: int, hidden: int, dropout: float, labels: int):
        super().__init__()
        self.lstm = nn.LSTM(size, hidden, bidirectional=True, batch_first=True)
        self.gru = nn.GRU(2 * hidden, hidden, bidirectional=True, batch_first=True)
        self.attention = nn.Linear(2 * hidden, 1)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(2 * hidden, labels)

    def forward(self, x, lengths):
        # Packing makes the recurrent layers skip the padding.
        x = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        x, _ = pad_packed_sequence(self.gru(self.lstm(x)[0])[0], batch_first=True)
        padding = torch.arange(x.shape[1], device=x.device) >= lengths.to(x.device)[:, None]
        weights = self.attention(x).masked_fill(padding[:, :, None], float("-inf")).softmax(dim=1)
        return self.output(self.dropout((weights * x).sum(dim=1)))


def token_ids(tokenizer, texts: list[str], limit: int) -> list[list[int]]:
    if not texts:
        return []
    return tokenizer(texts, add_special_tokens=False, truncation=True, max_length=limit)["input_ids"]


def join_ids(tokenizer, post: list[int], comment: list[int]) -> list[int]:
    """<s> post </s></s> comment </s>. Both parts were cut on their own, so neither removes the other."""
    start, end = tokenizer.bos_token_id, tokenizer.eos_token_id
    return [start, *post, end, end, *comment, end]


class StancePredictor:
    """Loads the language model and the trained network, and labels comments."""

    def __init__(self, tokenizer, language_model, network: StanceNetwork, config: dict, device: str):
        self.tokenizer, self.config, self.device = tokenizer, config, device
        self.language_model = language_model.to(device).eval()
        self.network = network.to(device).eval()

    @classmethod
    def load(cls, source: str | Path, device: str | None = None, revision: str | None = None,
             token: str | None = None, cache_dir: str | None = None) -> "StancePredictor":
        """`source` is a folder, or a Hugging Face name. In production also give `revision`
        (a commit), so that a later upload cannot change your system without notice."""
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        folder = Path(source)
        if not folder.is_dir():
            from huggingface_hub import snapshot_download

            folder = Path(snapshot_download(
                str(source), revision=revision, token=token, cache_dir=cache_dir, allow_patterns=[CONFIG_FILE, WEIGHTS_FILE]
            ))
        config = json.loads((folder / CONFIG_FILE).read_text(encoding="utf-8"))
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        where = {"revision": config["language_model_revision"], "cache_dir": cache_dir}
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        network = StanceNetwork(config["size"], config["hidden"], config["dropout"], len(config["labels"]))
        network.load_state_dict(load_file(folder / WEIGHTS_FILE))
        return cls(
            AutoTokenizer.from_pretrained(config["language_model"], **where),
            AutoModel.from_pretrained(config["language_model"], dtype=dtype, **where),
            network, config, device,
        )

    @torch.inference_mode()
    def predict(self, post: str, comments: list[str], batch_size: int = 64) -> list[dict]:
        """For each comment: the likeliest stance and the probability of every stance."""
        if not isinstance(post, str) or isinstance(comments, str) or not all(isinstance(c, str) for c in comments):
            raise TypeError("predict needs the post as one string and the comments as a list of strings")
        if any(not c.strip() for c in comments):
            raise ValueError("Empty comments have no stance; remove them first")
        post_ids = token_ids(self.tokenizer, [post.strip()], self.config["max_post_tokens"])[0]
        inputs = [
            join_ids(self.tokenizer, post_ids, c)
            for c in token_ids(self.tokenizer, [c.strip() for c in comments], self.config["max_comment_tokens"])
        ]
        order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))
        results = [None] * len(inputs)
        for at in range(0, len(order), batch_size):
            part = order[at : at + batch_size]
            batch = self.tokenizer.pad({"input_ids": [inputs[i] for i in part]}, return_tensors="pt").to(self.device)
            hidden = self.language_model(**batch).last_hidden_state.float()
            lengths = torch.tensor([len(inputs[i]) for i in part])
            for i, row in zip(part, self.network(hidden, lengths).softmax(dim=1).tolist()):
                chances = dict(zip(self.config["labels"], row))
                results[i] = {"stance": max(chances, key=chances.get), "probabilities": chances}
        return results

    def summarise(self, post: str, comments: list[str]) -> dict:
        """Expected share of each stance over a post's comments, as used by the fake news features."""
        if not comments:
            return {label: None for label in self.config["labels"]}
        rows = [r["probabilities"] for r in self.predict(post, comments)]
        return {label: sum(r[label] for r in rows) / len(rows) for label in self.config["labels"]}
