# Next steps

Handoff for continuing on a new machine. Steps 1 to 4 are done; steps 5 to 7 remain.
If you work with Claude Code there, start with: *"Read NEXT_STEPS.md and start step 5."*

## 1. Move the project

The code is on GitHub, on the branch `keepup-steps-1-2`:
`git clone -b keepup-steps-1-2 https://github.com/dr-m-wasim/KeepUp-Disjoint-Events-Experiment.git`.
Then copy `data/` by hand: Git ignores it on purpose.

| Copy | Skip |
|---|---|
| (from GitHub) all code, notebooks, `backup/`, `keepup.pdf` | `.venv/` (does not work on another machine) |
| `data/raw/` (`keepup.xlsx` and 11,974 files in `evidence/`) | `.cache/tmp/` |
| `data/processed/` (includes the finished sentiment scores) | `__pycache__/`, `.pytest_cache/` |
| `.cache/models/` (optional, saves a 1.1 GB download) | |

`keepup.xlsx` still contains commenter names and user names. The GitHub repository is public, so never add `data/` to it.

## 2. Set up and check

```
python -m venv .venv            # Python 3.12 was used; then activate it
pip install torch               # pick the command for your GPU at pytorch.org
pip install -r requirements.txt
python run.py prepare
python run.py features          # only if data/processed/title_sentiment.csv was not copied
python -m pytest -q
python run.py train
```

`requirements-lock.txt` lists the exact versions used on the current machine (Windows 11, i7-12700, 32 GB RAM,
RTX 4060 Ti 16 GB), with PyTorch for CUDA 13.0. An older NVIDIA driver needs another build; see `README.md`.
`config.yaml` is set for that machine: `device: cuda` stops with an error if no GPU is found, `batch_size: 16` was
as fast as 32 or 64, and `jobs: 6` as fast as 10.

Check that you get:

- `prepare`: 1,024 posts, 69,314 comments, 188 claims
- tests: 67 passed
- `train`, mean test F1 over 10 seeds (the third decimal may differ with other versions):

| Experiment | Random split | Event split |
|---|---|---|
| text | 0.742 | 0.562 |
| title_features | 0.617 | 0.517 |
| engagement | 0.497 | 0.489 |
| user | 0.568 | 0.542 |
| all_numeric | 0.647 | 0.536 |
| text_and_numeric | 0.734 | 0.540 |
| entailment | 0.571 | 0.502 |
| claim_entailment | 0.756 | 0.467 |
| text_and_entailment | 0.732 | 0.556 |
| text_and_claim_entailment | 0.739 | 0.549 |
| text_numeric_entailment | 0.737 | 0.544 |
| majority_baseline | 0.344 | 0.344 |

Another baseline to keep in view: predicting the commonest training label of a post's event, with no text at all,
gives accuracy 0.775 on random 90/10 splits and 0.517 on held-out events (see the EDA notebook).

## 3. Decisions already made

- Build **corrected versions only**. Do not re-run the original notebooks' mistakes.
- Labels: **1 = fake, 0 = true**, for posts and for claims.
- `claim_label` is **never a feature**. It equals the post label for 78% of posts.
- Title sentiment comes from a multilingual model, not TextBlob.
- Two splits, always reported side by side: `random` (as in the paper) and `event` (test stories unseen).
  Events are grouped into stories by `stories.yaml`. 5 folds, seeds 0-9.
- Fact-check articles stay in the evidence, and only results with them included are reported.
- Missing values stay missing. Choose models on validation data; score test data once.

## 4. Questions for you

- [ ] Review the second half of `stories.yaml`, which was made by reading the claims. Least certain:
      `cricket_stadium_chants`, `trump_on_imran_khan`, `richard_grenell`. Settle this before step 5,
      because changing it changes the event split.
- [ ] Unrelated events share a post URL: `eid21`/`eid97` and `eid49`/`eid51`. Probably copy-paste slips.
- [ ] Claim `c10` ("Scam alert: viral video spreads false information about US visa...") is labelled fake, but the
      evidence agrees with it. Check the label.
- [ ] Gold document `g142` is empty. If you have the article, paste it into `data/raw/evidence/g142.txt` and run `python run.py retrieve` and
      `python run.py entail` again.

## 5. Remaining steps

### Step 3: document retrieval (done; paper: MRR 0.89)

`python run.py retrieve` runs `src/retrieval.py` (about 7 minutes, 1 to 2 once the vectors are saved) and writes
`data/processed/retrieval.csv`: the top 10 documents per claim, each with its best passage and score.

| Counted as correct | Stage | MRR@10 | Correct first | Correct in top 10 |
|---|---|---|---|---|
| Gold document or an identical copy | First search | 0.851 | 73.9% | 98.4% |
| | Re-ranked | 0.659 | 39.4% | 98.4% |
| Also a web page holding the same article | First search | 0.939 | 91.0% | 98.4% |
| | Re-ranked | 0.930 | 89.9% | 98.4% |

- For 121 of 188 claims the gold article is in the collection twice: as `g*` and, with its menus and headline, as a
  web page `page_*`. The re-ranker prefers the page, which the strict measure counts as wrong. Report both measures.
- Re-ranking did not improve on the first search by either measure.
- The original notebook's 0.8996 used the strict measure, so compare it with 0.851 and 0.659, not with 0.939.
- Not found: `c140`, `c157`, and `c142`, whose gold document is empty.
- The 13 Urdu claims score lower (same article, re-ranked: 0.744), but every one is found.
- `g183` and `g184` are also copies of each other, apart from capitals, spaces or punctuation.

### Step 4: entailment (done; paper: mean probability 0.80)

`python run.py entail` runs `src/entailment.py` (about 2 minutes). Premise = evidence, hypothesis = claim or post,
with mDeBERTa (multilingual, in full precision because it fails in half). It uses the best passage of the top 3
different articles and keeps the highest entailment and the highest contradiction.

A statement is called fake if contradiction is higher than entailment; nothing is fitted:

| Compared with | Accuracy | Macro F1 | AUC | Always "fake": accuracy | Always "fake": macro F1 |
|---|---|---|---|---|---|
| 188 claims, claim label | 0.590 | 0.568 | 0.600 | 0.697 | 0.411 |
| 1,024 posts, post label | 0.560 | 0.560 | 0.563 | 0.524 | 0.344 |

- The signal is weak, and it does not improve the text model on either split.
- **Event fingerprint:** `claim_entailment` alone scores 0.756 on the random split, above text, but 0.467 on unseen
  events. All posts of an event share its values, so the model recognises the event, not the truth. The paper's
  entailment feature is per claim as well. Use the per-post group `entailment` in step 6, and report
  `claim_entailment` as evidence of the leak.
- Main cause of errors: a fact-check repeats the false claim before rejecting it, and the model reads that as support.
  54 of 131 fake claims are called true this way or similarly.
- The settings were fixed before scoring. Checked afterwards on the claims: 1 or 5 articles (AUC 0.557, 0.590) and
  60-word passages (0.508 to 0.495) are no better. Do not pick settings by these labels.
- Fact-checks are included as evidence (section 3). Say so in the write-up: for a new story, none may exist yet.

### Step 5: stance detection (paper: F1 0.68, accuracy 0.73)

Goal: label comments agree / disagree / query / comment, then summarise them per post.
Original: `backup/final_stance detection.ipynb`, cells 65-71 (XLM-RoBERTa, then BiLSTM, BiGRU, attention).

What to correct:

- It dropped every capitalised label, about half the comments. `data/processed/comments.csv` has them all.
- It split comments at random, so one post's comments were in both training and test.
- It made the per-post counts by predicting comments the model had been **trained on**.

Build `src/stance.py`:

1. Input is post text + comment text. Ignore padding in the attention and recurrent layers.
2. Split by **post** for `random` and by **story** for `event`, using the same folds as the fake news model.
3. Use class weights or report macro F1: the classes are uneven (31,739 / 22,688 / 9,028 / 5,859).
4. Create per-post features **out of fold**: a post's stance must always come from a model that never saw that
   post's comments. Training posts need this too (an inner set of folds inside the training data), otherwise their
   features look cleaner than the test posts' features.
5. Features per post: share of each stance and the log of the number of comments. 225 posts have no comments;
   keep their shares missing.

Out-of-fold features differ per split and seed, but `build_features` works once for the whole table. `run_once`
in `src/experiment.py` will need to add them after splitting. The existing `stance` group expects count columns,
so adapt it.

This is the heaviest step. The original kept XLM-RoBERTa frozen, so its outputs can be computed once and cached,
and only the small layers retrained per fold. Try one fold first and time it before starting all of them.

The human stance labels may be used as an upper-limit comparison, but not in the main result: a real system would
not have them.

### Step 6: fusion model and ablations (paper: F1 0.78)

Original: `backup/final_fake_news_detection_with_abalation_study.ipynb`. Settings are in Table 6 of the paper.

Architecture: XLM-RoBERTa text vectors into (a) a CNN, 768 > 64 > 32, and (b) a BiGRU with hidden size 64 and
attention; 14 numeric features into (c) a 32-unit layer; join (32 + 128 + 32 = 192) and classify. Dropout 0.4,
batch 32, Adam at 0.001, early stopping with patience 5.

What to correct:

- Failed joins left entailment, title length, sentiment and clickbait at 0, and left the title out of the text.
  This is already solved in our tables.
- It averaged the text into **one** vector first, so the CNN and BiGRU saw a sequence of length 1 and could not
  use word order. Feed them the token vectors.
- It chose the best epoch on the test set, which had 103 posts. Use validation F1.
- Numeric features were not scaled. Fit the scaling and gap-filling on training data only.
- Put the title before the comments, so cutting at 512 tokens never removes it.

The paper's 14 numeric features: likes, comments, followers, followings, verified, account age, four stance values,
entailment, title length, sentiment, clickbait.

Ablations (paper's Table 10, F1). Run each on both splits with all 10 seeds:

| Configuration | Paper F1 |
|---|---|
| Title only | 0.70 |
| Title + comments | 0.75 |
| Title + user features | 0.73 |
| Content + social engagement | 0.72 |
| Content + user profiling | 0.76 |
| All, without entailment | 0.76 |
| All, without stance and entailment | 0.73 |
| All features (KeepUp) | 0.78 |

Steps 1 and 2 already show that TF-IDF text alone reaches 0.742 on the random split, so include it as a baseline.

### Step 7: event-disjoint comparison

This is the new contribution. One table, each row on both splits:

1. Commonest label
2. Commonest label of the post's event (no text)
3. TF-IDF text
4. The fusion model
5. The ablations

Report:

- Mean and standard deviation over seeds, and the drop from random to event for each model.
- Differences between models seed by seed, since they share the same splits. Seeds reuse the same posts, so they
  are not independent; do not treat 10 seeds as 10 separate experiments in a significance test.
- Results with the test posts of a full set of 5 folds pooled, because stories differ a lot in size (the largest
  has 142 posts).
- Which stories the model gets wrong.

Say in the write-up that results differ from the paper partly because the pipeline was corrected, and that the
claim labels in the workbook were revised.

## 6. Adding code

- A new feature group is a function in `src/features.py` with `@feature_group("name")`, then a line under
  `experiments` in `config.yaml`.
- Join tables only with `safe_merge`. Failed joins caused the worst errors in the original.
- Save slow model outputs in `data/processed/` and fix the model revision, as `src/sentiment.py` does.
- Add tests that use a fake model, so the suite stays fast and needs no download.
- Lower `jobs` in `config.yaml` if memory is short; raise it on a bigger machine.
- Tick off the step in `README.md` when done.
