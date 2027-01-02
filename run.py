"""Command-line entry point.

python run.py prepare   clean and join raw data into data/processed
python run.py features  score title sentiment with a language model (downloads 1.1 GB once)
python run.py retrieve  rank the evidence documents for each claim (downloads 4.6 GB once)
python run.py entail    compare claims and posts with that evidence (downloads 0.6 GB once)
python run.py stance    label comments and summarise them per post (slow; can be stopped and continued)
python run.py train     run every experiment in config.yaml
python run.py fusion    train the KeepUp fusion model and its ablations (can be stopped and continued)
python run.py compare   compare all models on both splits (after train and fusion)
python run.py all       every step above, in order

python run.py export    train the final stance model on all posts and save it in models/stance
python run.py publish --repo USER/NAME   upload it to Hugging Face as a private repository
"""
import argparse

from src.compare import compare
from src.config import load_config
from src.data import load_table, prepare
from src.entailment import save_entailment
from src.experiment import run_experiments
from src.export import export_stance, publish_stance
from src.fusion import run_fusion
from src.retrieval import save_retrieval
from src.sentiment import save_title_sentiment
from src.stance import save_stance


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["prepare", "features", "retrieve", "entail", "stance", "train", "fusion", "compare", "all", "export", "publish"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--repo", help="Hugging Face name for publish, such as USER/NAME")
    args = parser.parse_args()
    if args.step == "publish" and not args.repo:
        parser.error("publish needs --repo USER/NAME")
    cfg = load_config(args.config)

    if args.step in ("prepare", "all"):
        prepare(cfg)
    if args.step in ("features", "all"):
        save_title_sentiment(load_table(cfg, "posts"), cfg)
    if args.step in ("retrieve", "all"):
        save_retrieval(cfg)
    if args.step in ("entail", "all"):
        save_entailment(cfg)
    if args.step in ("stance", "all"):
        save_stance(cfg)
    if args.step in ("train", "all"):
        run_experiments(cfg)
    if args.step in ("fusion", "all"):
        run_fusion(cfg)
    if args.step in ("compare", "all"):
        compare(cfg)
    if args.step == "export":
        export_stance(cfg)
    if args.step == "publish":
        publish_stance(cfg, args.repo)


if __name__ == "__main__":
    main()
