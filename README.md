# KeepUp: reproduction and event-disjoint experiment

Rebuilds the KeepUp fake news pipeline (Array 29, 2026, 100687) with the problems of the
original notebooks corrected, then tests it on events it has never seen. The paper splits
posts at random, so the same events appear in training and test.

## Quick start

Needs Python 3.10 or newer, and the dataset in `data/raw/` (`keepup.xlsx` and `evidence/*.txt`).

```
pip install -r requirements.txt
python run.py prepare    # clean and join the raw data into data/processed
python run.py features   # score title sentiment (downloads a 1.1 GB model once)
python run.py retrieve   # rank evidence for each claim (downloads 4.6 GB once)
python run.py entail     # compare claims and posts with the evidence (downloads 0.6 GB once)
python run.py stance     # label comments (about 65 minutes on an RTX 4060 Ti; can be stopped and continued)
python run.py train      # run the experiments in config.yaml
python run.py fusion     # train the KeepUp model and its ablations (about 1 hour)
python run.py compare    # compare all models on both splits
pytest                   # run the checks
```

On Windows, install a GPU build of PyTorch first, for example
`pip install torch --index-url https://download.pytorch.org/whl/cu130`. Without a GPU, set `device: cpu` in `config.yaml`.
On an older NVIDIA driver (CUDA 11.x), use
`pip install torch==2.7.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118`.

## Use the stance model in another program

```
python run.py export                       # after `stance`: saves models/stance
python run.py publish --repo USER/NAME     # optional: private upload to Hugging Face
```

`models/stance/README.md` shows how to load it.

## Progress

- [x] 1. Data loading, story groups, random and event-disjoint splits
- [x] 2. Post and user features
- [x] 3. Document retrieval (paper: MRR 0.89)
- [x] 4. Entailment
- [x] 5. Stance detection (paper: F1 0.68)
- [x] 6. Fusion model and ablations (paper: F1 0.78)
- [x] 7. Event-disjoint comparison
- [x] 8. Tuned settings from the v4 notebook (no improvement)
- [ ] 9. Fine-tune XLM-RoBERTa

Results of every step, and how to move to another machine, are in `NEXT_STEPS.md`.

## Layout

| File | What it does |
|---|---|
| `config.yaml` | Paths, seeds, splits, models, experiments |
| `stories.yaml` | Event IDs that cover the same real-world story |
| `src/cleaning.py` | Parse counts, dates, labels and garbled text |
| `src/data.py` | Load, join, save and split the tables |
| `src/sentiment.py` | Multilingual title sentiment |
| `src/retrieval.py` | Evidence search and its scores |
| `src/entailment.py` | Does the evidence support or contradict each claim and post |
| `src/stance.py` | Train and score stance networks for every split |
| `src/fusion.py` | The KeepUp fusion model and its ablations |
| `src/compare.py` | Final comparison, with intervals over stories |
| `src/stance_model.py` | The stance model for use in other programs |
| `src/export.py` | Train, save and upload the final stance model |
| `src/device.py` | Choose GPU or CPU and run language models |
| `src/features.py` | Feature groups |
| `src/models.py` | Models and preprocessing |
| `src/checks.py` | Join and feature checks |
| `src/experiment.py` | Training loop and results |
| `notebooks/01_eda.ipynb` | Data exploration and findings |
| `backup/` | Original notebooks, for reference only |

## Rules

- Labels are 1 = fake, 0 = true, for posts and claims.
- `claim_label` is never a feature: it nearly gives away the post label.
- Missing values stay missing; they are not turned into 0.
- Models are chosen on validation data. Test data is scored once.
- Report the mean and spread over seeds, next to `majority_baseline`.
