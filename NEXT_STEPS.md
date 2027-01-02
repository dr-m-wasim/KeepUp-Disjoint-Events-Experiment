# Next steps

Handoff for continuing on a new machine. Steps 1 to 8 are done; step 9 is next. Section 5 holds the results.
If you work with Claude Code there, start with: *"Read NEXT_STEPS.md."*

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
- tests: 85 passed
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
| stance | 0.557 | 0.543 |
| human_stance (upper limit) | 0.563 | 0.541 |
| text_and_stance | 0.737 | 0.586 |
| text_and_human_stance (upper limit) | 0.738 | 0.578 |
| all_features | 0.725 | 0.573 |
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
- Use only models named in the paper, and no large language models.
- Missing values stay missing. Choose models on validation data; score test data once.

## 4. Questions for you

- [x] `stories.yaml`: reviewed, groups kept as they are. Changing them now would change every event-split result.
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

### Step 5: stance detection (done; paper: F1 0.68, accuracy 0.73)

`python run.py stance` runs `src/stance.py` (about 65 minutes; it continues where it stopped). Same design as the
original: frozen XLM-RoBERTa, BiLSTM, BiGRU, attention, now ignoring padding and with every label included. Six networks
are trained per split and seed: one for the validation and test posts, and five inner folds so that training posts also
get their stance from a network that never saw them. Settings were fixed before scoring.

| Test comments come from | Macro F1 | Accuracy | Commonest label: accuracy |
|---|---|---|---|
| Posts not seen in training (`random`, 10 seeds) | 0.553 | 0.574 | 0.463 |
| Stories not seen in training (`event`, 10 seeds) | 0.530 | 0.548 | 0.456 |
| Any post, comments split at random as in the original (2 seeds) | 0.712 | 0.739 | |

- **The paper's stance score depends on its split.** With comments of one post in both training and test, this network
  matches the paper; on unseen posts it does not. Dropping the capitalised labels makes no difference (0.708).
- On unseen stories "query" is easiest (F1 0.72) and "disagree" hardest (0.32).
- As features, stance holds up on unseen events (0.543 alone). With text it gives the best event score so far, 0.586
  against 0.562, but it wins in only 5 of 10 seeds, so this is not established. It adds nothing on the random split.
- Human labels do no better than predicted ones, so a better stance model would probably not help the detector.
- Shares are averages of the predicted probabilities. 225 posts have no comments; their shares stay missing.

**Final model.** `python run.py export` trains one network on all posts and saves it in `models/stance/`, with its model
card and `stance_model.py`, which works without this project. `python run.py publish --repo USER/NAME` uploads that
folder to Hugging Face as a private repository (log in first with `hf auth login`). Choose a licence and check that
sharing is allowed before making it public. The detector itself is to be exported after step 6.

### Step 6: fusion model and ablations (done; paper: F1 0.78)

`python run.py fusion` runs `src/fusion.py` (180 networks, about 30 minutes; it continues where it stopped). The sizes
and training settings are those of the paper's Table 6. The problems of the original are corrected: token sequences
instead of one average vector, title first, padding ignored, scaling fitted on training data, best epoch chosen on
validation F1. Predictions for every test post are in `results/fusion_predictions.csv`, for step 7.

Test macro F1 over 10 seeds: mean ± standard deviation (variance).

| Configuration | Paper | Random split | Event split |
|---|---|---|---|
| Title only | 0.70 | 0.738 ± 0.035 (0.00126) | 0.584 ± 0.045 (0.00200) |
| Title + comments | 0.75 | 0.693 ± 0.045 (0.00205) | 0.584 ± 0.066 (0.00435) |
| Title + user features | 0.73 | 0.745 ± 0.056 (0.00317) | 0.558 ± 0.058 (0.00342) |
| Content + social engagement | 0.72 | 0.694 ± 0.044 (0.00193) | 0.582 ± 0.045 (0.00201) |
| Content + user profiling | 0.76 | 0.709 ± 0.034 (0.00113) | 0.579 ± 0.070 (0.00489) |
| All, without entailment | 0.76 | 0.702 ± 0.032 (0.00102) | 0.571 ± 0.079 (0.00621) |
| All, without stance and entailment | 0.73 | 0.708 ± 0.041 (0.00167) | 0.584 ± 0.071 (0.00507) |
| All features (KeepUp) | 0.78 | 0.702 ± 0.049 (0.00240) | 0.601 ± 0.075 (0.00560) |
| KeepUp with entailment per claim |  | 0.705 ± 0.044 (0.00191) | 0.604 ± 0.077 (0.00599) |
| TF-IDF, title | | 0.742 ± 0.036 (0.00132) | 0.562 ± 0.053 (0.00283) |
| TF-IDF, title + comments | | 0.705 ± 0.037 (0.00136) | 0.588 ± 0.056 (0.00309) |

- **The paper's 0.78 is not reproduced** once the pipeline is corrected: 0.702 on the random split.
- **KeepUp does not clearly beat TF-IDF on the same text**: -0.003 random (6 of 10 seeds better), +0.013 event (7 of 10).
- On the random split the title alone is as good as anything; adding comments lowers F1 by 0.044 (worse in 9 of 10).
- On unseen events KeepUp has the highest mean of the paper's configurations (0.601), but the differences are
  smaller than the spread over seeds. Entailment helps most consistently (+0.031, 9 of 10 seeds); stance does not help.
- Entailment per claim, which on its own identifies the event (step 4), makes no difference inside this model.
- Validation F1 is higher than test F1, most of all on the event split (0.649 against 0.583).
- The original picked its best epoch on its 103 test posts, from one split. That may explain part of its 0.78; not tested.
- **Check before comparing with Table 10:** its rows do not seem to match the notebook. The notebook's text was title +
  comments in every configuration; the row "Title only" matches its output for title + title features, and "Title + User
  Behavior" its output for "only title". Here each configuration is built as the paper describes it.
- The numeric branch has more than the paper's 14 inputs: entailment and contradiction are separate, and the number of
  comments and markers for missing values are added.

### Step 7: event-disjoint comparison (done)

`python run.py compare` runs `src/compare.py` (seconds; needs `train` and `fusion` first). It checks that every model was
tested on the same posts, and writes `results/comparison*.csv`: scores, drops, differences and a table per story.

Test macro F1. "Seeds" is mean ± standard deviation over 10 seeds (variances are in `comparison.csv`). "Pooled" scores
all posts of a full set of 5 folds together; brackets hold a 95% interval from resampling whole stories 5,000 times.

| Model | Random, seeds | Event, seeds | Random, pooled | Event, pooled | Change, pooled |
|---|---|---|---|---|---|
| Commonest label | 0.344 ± 0.001 | 0.344 ± 0.005 | 0.344 (0.313 to 0.382) | 0.344 (0.313 to 0.382) | +0.000 (+0.000 to +0.000) |
| Commonest label of the post's event (no text) | 0.753 ± 0.030 | 0.344 ± 0.005 | 0.753 (0.693 to 0.812) | 0.344 (0.313 to 0.382) | -0.409 (-0.471 to -0.342) |
| TF-IDF, title | 0.742 ± 0.036 | 0.562 ± 0.053 | 0.742 (0.687 to 0.776) | 0.577 (0.500 to 0.631) | -0.166 (-0.234 to -0.109) |
| TF-IDF, title + comments | 0.705 ± 0.037 | 0.588 ± 0.056 | 0.706 (0.658 to 0.738) | 0.600 (0.537 to 0.639) | -0.106 (-0.162 to -0.063) |
| **KeepUp, all features** | 0.702 ± 0.049 | 0.601 ± 0.075 | 0.705 (0.656 to 0.737) | 0.615 (0.553 to 0.652) | -0.090 (-0.146 to -0.050) |
| Title only | 0.738 ± 0.035 | 0.584 ± 0.045 | 0.739 (0.691 to 0.771) | 0.596 (0.545 to 0.638) | -0.143 (-0.192 to -0.095) |
| Title + comments | 0.693 ± 0.045 | 0.584 ± 0.066 | 0.695 (0.639 to 0.730) | 0.604 (0.555 to 0.638) | -0.090 (-0.134 to -0.049) |
| Title + user features | 0.745 ± 0.056 | 0.558 ± 0.058 | 0.746 (0.703 to 0.780) | 0.576 (0.521 to 0.612) | -0.170 (-0.231 to -0.122) |
| Content + social engagement | 0.694 ± 0.044 | 0.582 ± 0.045 | 0.698 (0.651 to 0.735) | 0.594 (0.551 to 0.622) | -0.105 (-0.147 to -0.065) |
| Content + user profiling | 0.709 ± 0.034 | 0.579 ± 0.070 | 0.711 (0.664 to 0.750) | 0.589 (0.543 to 0.628) | -0.122 (-0.163 to -0.081) |
| All, without entailment | 0.702 ± 0.032 | 0.571 ± 0.079 | 0.704 (0.657 to 0.737) | 0.590 (0.531 to 0.628) | -0.114 (-0.169 to -0.071) |
| All, without stance and entailment | 0.708 ± 0.041 | 0.584 ± 0.071 | 0.708 (0.653 to 0.744) | 0.600 (0.538 to 0.639) | -0.108 (-0.163 to -0.064) |
| KeepUp with entailment per claim | 0.705 ± 0.044 | 0.604 ± 0.077 | 0.706 (0.649 to 0.744) | 0.618 (0.564 to 0.652) | -0.088 (-0.133 to -0.049) |

What this supports:

- **Random splits reward knowing the event.** The commonest training label of a post's event, without reading the post,
  scores 0.753: above every model in this table, and above KeepUp by 0.048 (0.001 to 0.103). On unseen events it falls to 0.344.
- **Every model that reads posts drops on unseen stories**, by 0.088 to 0.170, and no interval includes zero.
- All of them still beat the commonest label there (KeepUp by 0.271, 0.192 to 0.318), so they learn something that carries over.
- **KeepUp is not shown to beat TF-IDF on the same text**: +0.015 on unseen events (-0.015 to +0.046), -0.001 random.
- Removing entailment costs KeepUp 0.025 on unseen events (0.003 to 0.049; 9 of 10 seeds). This is the only ablation with
  the full feature set whose interval excludes zero, and only just. With 12 comparisons per split, one such result can
  be chance: call it suggestive. Stance shows no benefit.

Errors of KeepUp on unseen stories:

- It calls too much fake: it finds 70% of fake posts but recognises only 54% of true ones (random split: 77% and 65%).
- Of the 24 stories with 10 or more posts it is right less than half the time on 6: Sharia courts (`eid67`), student
  federation (`eid186`), Arshad Nadeem, Toronto Pearson (`eid47`), Crusteez, and the Pakistan-Afghanistan border. Arshad Nadeem is
  the largest of them (56 posts, 75% true, 38% right).
- It does worst on YouTube and Twitter posts (57%), better on Facebook (63%) and Instagram (67%). Urdu script and other
  posts are equally hard (63% and 62%).

Limits to state in the write-up:

- Results differ from the paper partly because the pipeline was corrected, and the claim labels were revised.
- The intervals cover which stories were collected, not retraining, and are not corrected for the number of comparisons.
- Stories were grouped by hand (`stories.yaml`). Fact-checks are part of the evidence.
- Seeds share posts, so do not run a significance test that treats them as 10 experiments.

### Step 8: tuned settings (done; no improvement)

The settings come from `backup/KeepUp_tuned_model_v4_Final_Adam.ipynb`; **nothing was searched for here**. One setting is
used everywhere: the one that came first most often in that notebook's nested search (5 of 15 folds; the next two 3 each).
It is `fusion_tuned` in `config.yaml`: 128 channels, hidden size 96, dropout 0.3, learning rate 0.00126, batch size 32,
weight decay 0.1, label smoothing 0.1. The notebook's fixed choices come with it: 256 tokens, mean of the last 4 layers,
normalised inputs, gradient clipping, best epoch by validation loss. `python run.py fusion` trains both versions.

Test macro F1 over 10 seeds: mean ± standard deviation, with the variance in brackets for the tuned version.

| Configuration | Random, Table 6 | Random, tuned | Event, Table 6 | Event, tuned |
|---|---|---|---|---|
| Title only | 0.738 ± 0.035 | 0.730 ± 0.043 (0.00185) | 0.584 ± 0.045 | 0.585 ± 0.078 (0.00608) |
| Title + comments | 0.693 ± 0.045 | 0.688 ± 0.025 (0.00064) | 0.584 ± 0.066 | 0.591 ± 0.048 (0.00232) |
| Title + user features | 0.745 ± 0.056 | 0.715 ± 0.045 (0.00207) | 0.558 ± 0.058 | 0.589 ± 0.054 (0.00291) |
| Content + social engagement | 0.694 ± 0.044 | 0.677 ± 0.015 (0.00023) | 0.582 ± 0.045 | 0.575 ± 0.057 (0.00320) |
| Content + user profiling | 0.709 ± 0.034 | 0.687 ± 0.041 (0.00167) | 0.579 ± 0.070 | 0.590 ± 0.060 (0.00358) |
| All, without entailment | 0.702 ± 0.032 | 0.685 ± 0.037 (0.00136) | 0.571 ± 0.079 | 0.614 ± 0.078 (0.00606) |
| All, without stance and entailment | 0.708 ± 0.041 | 0.693 ± 0.041 (0.00166) | 0.584 ± 0.071 | 0.571 ± 0.055 (0.00303) |
| **All features (KeepUp)** | 0.702 ± 0.049 | 0.677 ± 0.040 (0.00158) | 0.601 ± 0.075 | 0.584 ± 0.066 (0.00441) |

- **Tuned KeepUp minus KeepUp, pooled:** -0.026 on the random split (-0.049 to -0.006; better in 3 of 10 seeds) and
  -0.025 on unseen events (-0.063 to +0.020; 4 of 10). Worse on random splits; no proven difference on unseen events.
- It still calls too much fake on unseen stories: it finds 71% of fake posts and 48% of true ones (before: 70% and 54%).
  Arshad Nadeem improves from 38% to 57% right, but Dream Bazaar falls from 64% to 40%.
- "All, without entailment" has the highest event mean (0.614). It is one of many comparisons, and its margin is
  well within the spread over seeds: do not choose it for that.
- **The notebook's own gain was not proven either:** accuracy 0.598 to 0.632, +0.034 (-0.010 to +0.075). Its tuned model
  was also more than these settings: each prediction averaged 20 networks (5 settings, 4 inner folds), with 36 numeric
  features and stance taken from the human comment labels. Which of these mattered was not tested.
- Its search used these same posts, so the settings are not fully independent of the test stories. That would favour the
  tuned version, which makes the lack of a gain more convincing.

### Step 9: fine-tune XLM-RoBERTa (next)

So far XLM-RoBERTa-base is frozen and only small networks on top are trained. Next, train the encoder itself.

- Use only models named in the paper, and no large language models (LLMs).
- Use one fixed setting chosen beforehand, without a search. Same splits, seeds and validation rule as above.
- Start with title + comments and a plain classification layer, against "Title + comments" and TF-IDF. Add the
  numeric branch only if that helps.
- With about 800 training posts it can overfit to stories: use a small learning rate, few epochs, and early stopping.
- Judge it on the event split. A gain on random splits alone may only mean that it recognises events.
- Ideas to test separately afterwards: weight stories equally in training, and average several networks.

## 6. Adding code

- A new feature group is a function in `src/features.py` with `@feature_group("name")`, then a line under
  `experiments` in `config.yaml`.
- Join tables only with `safe_merge`. Failed joins caused the worst errors in the original.
- Save slow model outputs in `data/processed/` and fix the model revision, as `src/sentiment.py` does.
- Add tests that use a fake model, so the suite stays fast and needs no download.
- Lower `jobs` in `config.yaml` if memory is short; raise it on a bigger machine.
- Tick off the step in `README.md` when done.
