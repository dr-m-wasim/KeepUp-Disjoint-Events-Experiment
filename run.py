"""Command-line entry point.

python run.py sample    create synthetic example data in data/raw
python run.py prepare   clean and join raw data into one dataset
python run.py train     run every experiment in config.yaml
python run.py all       prepare, then train
"""
import argparse

from src.config import load_config
from src.data import prepare
from src.experiment import run_experiments
from src.sample_data import make_sample_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["sample", "prepare", "train", "all"])
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.step == "sample":
        make_sample_data(cfg["paths"]["raw"])
    if args.step in ("prepare", "all"):
        prepare(cfg)
    if args.step in ("train", "all"):
        run_experiments(cfg)


if __name__ == "__main__":
    main()
