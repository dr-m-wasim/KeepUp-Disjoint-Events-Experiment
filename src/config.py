"""Load config.yaml and turn its paths into absolute paths."""
from pathlib import Path

import yaml


def load_config(path: str | Path = "config.yaml") -> dict:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["paths"] = {name: path.parent / p for name, p in cfg["paths"].items()}
    return cfg
