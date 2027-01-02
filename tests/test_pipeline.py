import numpy as np
import pandas as pd
import pytest

from src.checks import check_features, safe_merge
from src.cleaning import clean_platform, normalise_labels, parse_count, parse_date, repair_text
from src.config import load_config
from src.device import pick_device
from src.data import STANCES, WORKBOOK, load_evidence, load_stories, load_table, prepare, split
from src.experiment import run_experiments, summarise
from src.features import GROUPS
from src import compare, entailment, export, fusion, retrieval, sentiment, stance


def write_workbook(folder, n_posts=200, n_events=40):
    """A tiny made-up workbook with the real column names and the real kinds of mess."""
    rng = np.random.default_rng(0)
    events = [f"eid{i}" for i in range(1, n_events + 1)]
    label = rng.integers(0, 2, n_posts)
    ids = np.arange(1, n_posts + 1)
    sheets = {
        "Events": pd.DataFrame({
            "Event-id": events, "Event Name": "name", "claim-id": [e.replace("eid", "c") for e in events],
            "claim": "a claim", "claim-category": "Social ",
            "claim-goldevidence": [e.replace("eid", "g") for e in events], "label (1:Fake)": rng.integers(0, 2, n_events),
        }),
        "post features": pd.DataFrame({
            "Event-id": rng.choice(events, n_posts), "post-id": ids, "platform": "Facabook",
            "post-title": [f"{'shocking' if y else 'official'} news {i}{' today' * (i % 2)}" for i, y in zip(ids, label)],
            "post-label": label, "timestamp": "11\\8\\2024", "likescount": "1.3K", "commentscount": 2,
            "views": "23k views", "shares": "*", "reposts": None,
        }),
        "comments": pd.DataFrame({
            "post-id": [1, 1, 2, 3, None], "commenttext": ["yes", "null", "no", None, "lost"],
            "comment label": ["Agree", "query", "Disagree ", "comment", "agree"],
        }),
        "user features": pd.DataFrame({
            "post-id": ids, "followers": "4.41M subscribers", "followings": "-", "posts count": 5,
            "is user verified(0 verified, 1 unverified)": [0, 1, None, 0] * (n_posts // 4), "joining date": "Joined April 2024",
        }),
    }
    folder.mkdir(parents=True)
    with pd.ExcelWriter(folder / WORKBOOK) as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name, index=False)


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config("config.yaml")
    cfg["paths"] = {name: tmp_path / name for name in ("raw", "processed", "results", "cache", "models")}
    cfg["paths"]["stories"] = tmp_path / "stories.yaml"
    cfg["paths"]["stories"].write_text("merged: [eid1, eid2]\n")
    cfg["seeds"] = [0, 1]
    write_workbook(cfg["paths"]["raw"])
    return cfg


# --- checks -----------------------------------------------------------------

def test_merge_fails_when_keys_do_not_match():
    left = pd.DataFrame({"id": ["eid1", "eid2"]})
    right = pd.DataFrame({"id": ["c1", "c2"], "score": [0.1, 0.9]})
    with pytest.raises(ValueError, match="matched"):
        safe_merge(left, right, on="id")


def test_merge_fails_on_duplicate_keys():
    left = pd.DataFrame({"id": [1]})
    right = pd.DataFrame({"id": [1, 1], "score": [0.1, 0.9]})
    with pytest.raises(ValueError, match="not unique"):
        safe_merge(left, right, on="id")


def test_constant_feature_fails():
    with pytest.raises(ValueError, match="no information"):
        check_features(pd.DataFrame({"dead": [0, 0, 0]}))


# --- cleaning ---------------------------------------------------------------

def test_labels_are_normalised_and_unknown_ones_fail():
    assert normalise_labels(pd.Series(["Agree", " agree "]), ["agree"]).tolist() == ["agree", "agree"]
    with pytest.raises(ValueError, match="Unknown"):
        normalise_labels(pd.Series(["agre"]), ["agree"])


@pytest.mark.parametrize("raw, expected", [
    (7, 7), ("1.3K", 1300), ("9,990", 9990), ("3,8k", 3800), ("1.2 M", 1.2e6), ("23k views", 23000),
    ("212kvideos", 212000), ("12 members", 12), ("122.K Members", 122000), ("2.5K\xa0", 2500), ("99+", 99),
])
def test_parse_count(raw, expected):
    assert parse_count(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["*", "-", "N\\A", "81-25", "20,18", "1900-01-09 00:00:00", None, float("nan")])
def test_parse_count_keeps_non_counts_missing(raw):
    assert np.isnan(parse_count(raw))


@pytest.mark.parametrize("raw, expected", [
    ("2024-08-15T15:56:41.000Z", "2024-08-15"), ("11\\8\\2024", "2024-08-11"), ("15/5/2016", "2016-05-15"),
    ("3:18 AM · Aug 15, 2024", "2024-08-15"), ("Wednesday  1 September 2021 at 19:52", "2021-09-01"),
    ("Tuesday, February 25, 2025 at 7:20 AM", "2025-02-25"), ("Joined December 2016", "2016-12-01"),
    ("00-Sep-13", "2013-09-01"), ("Dec-24-2010", "2010-12-24"), ("22,june,2020", "2020-06-22"),
    ("2\\SEP\\2024", "2024-09-02"), ("12,june 2013", "2013-06-12"), ("oct,2021", "2021-10-01"),
    ("15-Mar-24", "2024-03-15"), ("May 12\n2024", "2024-05-12"), (pd.Timestamp("2022-05-10"), "2022-05-10"),
])
def test_parse_date(raw, expected):
    assert parse_date(raw) == pd.Timestamp(expected)


@pytest.mark.parametrize("raw", ["March 30 at 9:43 PM", "4 moths ago", "25_Feb", "1;25pm", "NaT", "-", "not visible", "Nov 28, 20203", None])
def test_parse_date_without_a_known_year_is_missing(raw):
    assert parse_date(raw) is pd.NaT


def test_repair_text_fixes_garbled_text_only():
    assert repair_text("cÃ³mo") == "cómo"
    for fine in ["cómo", "یہ خبر غلط ہے", "great ❤️", "Â", "plain"]:
        assert repair_text(fine) == fine


def test_platform_spellings():
    raw = ["Facabook", " Instagram ", "insagram", "YouTube", "teitter", "x.com", "x.thread", None]
    assert [clean_platform(v) for v in raw] == ["facebook", "instagram", "instagram", "youtube", "twitter", "twitter", "other", "other"]


# --- loading and joining ----------------------------------------------------

def test_prepare_joins_and_cleans(cfg):
    prepare(cfg)
    posts, comments = load_table(cfg, "posts"), load_table(cfg, "comments")
    assert len(posts) == 200 and posts["claim_id"].notna().all()
    first = posts.iloc[0]
    assert (first["likes"], first["views"], first["followers"]) == (1300, 23000, 4.41e6)
    assert posts["verified"].head(3).fillna(-1).tolist() == [1, 0, -1]  # 0 in the sheet means verified
    assert posts["shares"].isna().all() and posts["joined_at"].iloc[0] == pd.Timestamp("2024-04-01")
    assert comments["stance"].tolist() == ["agree", "query", "disagree"]  # capitals kept, incomplete rows dropped
    assert comments["text"].tolist() == ["yes", "null", "no"]  # the word "null" survives the CSV


def test_story_file_mistakes_fail(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("a: [eid1, eid9]\nb: [eid1]\n")
    with pytest.raises(ValueError, match="eid1.*eid9"):
        load_stories(path, pd.Series(["eid1", "eid2"]))


def test_same_post_in_two_stories_fails(cfg):
    path = cfg["paths"]["raw"] / WORKBOOK
    book = pd.read_excel(path, sheet_name=None)
    book["post features"].loc[[0, 1], "post-title"] = "same post"
    book["post features"].loc[[0, 1], "Event-id"] = ["eid3", "eid4"]
    with pd.ExcelWriter(path) as writer:
        for name, table in book.items():
            table.to_excel(writer, sheet_name=name, index=False)
    with pytest.raises(ValueError, match="identical post"):
        prepare(cfg)


# --- features ---------------------------------------------------------------

def feature_rows():
    day = pd.Timestamp
    return pd.DataFrame({
        "text": ["You won\u2019t believe this", "plain title here now"], "sentiment": [0.5, -0.2],
        "likes": [0, np.nan], "comments": [3, 9], "followers": [0, 99], "followings": [1, np.nan],
        "verified": [1, np.nan], "posted_at": [day("2024-01-01"), day("2024-01-01")],
        "joined_at": [day("2025-12-31"), day("2023-01-01")],
        "entailment": [0.1, 0.8], "contradiction": [0.7, 0.1],
        **{f"{kind}_{s}": [0.2, 0.3] for kind in ("stance", "human") for s in STANCES}, "stance_total": [4, 0],
        "claim_entailment": [0.2, 0.9], "claim_contradiction": [0.6, 0.0],
    })


def test_feature_values():
    df = feature_rows()
    title = GROUPS["title"](df)
    assert title["clickbait"].tolist() == [1, 0]  # curly apostrophes count too
    assert np.expm1(title["words"]).tolist() == pytest.approx([4, 4])
    user = GROUPS["user"](df)
    assert np.isnan(user["account_days"][0])  # joined after posting: impossible, so missing
    assert user["account_days"][1] == 1096
    assert np.isnan(user["verified"][1]) and np.isnan(GROUPS["engagement"](df)["likes"][1])


def test_label_columns_are_never_features():
    source = feature_rows().assign(label=[0, 1], claim_label=[0, 1])
    for group in GROUPS:
        changed = source.assign(label=[1, 0], claim_label=[1, 0])
        pd.testing.assert_frame_equal(GROUPS[group](source), GROUPS[group](changed))


def test_sentiment_is_scored_once_per_title_and_goes_stale_loudly(cfg, monkeypatch):
    seen = []
    monkeypatch.setattr(sentiment, "score_texts", lambda t, *args: seen.extend(t) or fake_scores(t))
    posts = pd.DataFrame({"text": ["a", "bb", "a"]})
    cfg["paths"]["processed"].mkdir()
    sentiment.save_title_sentiment(posts, cfg)
    assert seen == ["a", "bb"]
    assert sentiment.add_title_sentiment(posts, cfg)["sentiment"].tolist() == pytest.approx([1 / 7, 2 / 7, 1 / 7])
    with pytest.raises(ValueError, match="matched"):
        sentiment.add_title_sentiment(pd.DataFrame({"text": ["edited"]}), cfg)


def test_asking_for_a_missing_gpu_fails(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert pick_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="CUDA"):
        pick_device("cuda")


def test_names_and_links_are_masked():
    assert sentiment.mask_names_and_links("hi @ali see https://x.com/a a@b.com") == "hi @user see http a@b.com"


# --- retrieval ---------------------------------------------------------------

def test_passages_overlap_and_cover_every_word():
    docs = pd.Series({"a": " ".join(map(str, range(12))), "b": "one two", "empty": "", "exact": "1 2 3 4 5"})
    p = retrieval.split_passages(docs, words=5, overlap=2)
    assert p[p["document"] == "a"]["text"].tolist() == ["0 1 2 3 4", "3 4 5 6 7", "6 7 8 9 10", "9 10 11"]
    assert p["document"].tolist() == ["a"] * 4 + ["b", "exact"]
    with pytest.raises(ValueError, match="overlap"):
        retrieval.split_passages(docs, words=5, overlap=5)


WORDS = ["cat", "dog", "fish", "bird"]


def fake_embed(texts, cfg):
    return np.array([[t.split().count(w) for w in WORDS] for t in texts], dtype=float)


def test_retrieval_ranks_by_best_passage_and_counts_copies(cfg, monkeypatch):
    calls = []
    monkeypatch.setattr(retrieval, "embed", lambda t, c: calls.append(len(t)) or fake_embed(t, c))
    # The second model prefers passages that say "really".
    monkeypatch.setattr(retrieval, "rerank_scores", lambda pairs, c: np.array([float("really" in p) for _, p in pairs]))
    cfg["retrieval"] = {"passage_words": 3, "passage_overlap": 0, "top_k": 2}
    docs = pd.Series({
        "d1": "cat cat cat", "d2": "x x x cat cat really", "d3": "Cat, cat really", "d4": "dog", "d5": "DOG!", "d6": "",
    })
    claims = pd.DataFrame({
        "claim_id": ["c2", "c1", "c3"], "claim": ["cat", "dog", "fish"], "gold_evidence": ["d2", "d5", "d6"],
    })
    found = retrieval.retrieve(claims, docs, cfg)
    assert found["claim_id"].tolist() == ["c2", "c2", "c1", "c1", "c3", "c3"]
    first = found.iloc[0]
    assert (first["document"], first["passage"], first["first_rank"]) == ("d2", "cat cat really", 2)
    scores = retrieval.evaluate(found, claims, docs)
    # c2: second, then first. c1: d4 is a copy of the gold d5, so first. c3: empty gold is never found.
    assert scores.loc["gold", "mrr"].tolist() == pytest.approx([1.5 / 3, 2 / 3])
    assert scores.loc["gold", "correct_in_top"].tolist() == pytest.approx([2 / 3, 2 / 3])
    retrieval.retrieve(claims, docs, cfg)
    assert calls == [3, 6, 3]  # passage vectors are computed once, then read from disk


def test_a_web_page_holding_the_gold_article_is_the_same_article():
    article = " ".join(f"w{i}" for i in range(40))
    docs = pd.Series({"g1": article, "page_1": f"Menu Home {article.upper()} Share", "page_2": "other " * 40, "g2": ""})
    claims = pd.DataFrame({"claim_id": ["c1", "c2"], "gold_evidence": ["g1", "g2"]})
    found = pd.DataFrame({
        "claim_id": ["c1", "c1", "c2"], "document": ["page_1", "g1", "page_2"], "first_rank": [1, 2, 1], "rank": [1, 2, 1],
    })
    scores = retrieval.evaluate(found, claims, docs)["mrr"]
    assert scores["gold"].tolist() == [0.25, 0.25]  # an empty gold document is never found
    assert scores["same article"].tolist() == [0.5, 0.5]


# --- entailment -------------------------------------------------------------

def test_repeated_articles_are_used_once():
    article = " ".join(f"w{i}" for i in range(40))
    docs = pd.Series({"page_1": f"Menu {article}", "g1": article, "g2": "another story", "g3": "third story"})
    found = pd.DataFrame({"claim_id": "c1", "rank": [1, 2, 3, 4], "document": docs.index, "passage": docs.values})
    assert entailment.distinct_articles(found, docs, 2)["document"].tolist() == ["page_1", "g2"]


def fake_nli(pairs, cfg):
    """Evidence that says "no" contradicts; evidence that shares the first word supports."""
    return pd.DataFrame([
        {"entailment": float(p.split()[0] == h.split()[0]), "contradiction": 0.9 * ("no" in p.split())} for p, h in pairs
    ])


def test_entailment_scores_join_and_go_stale_loudly(cfg, monkeypatch):
    monkeypatch.setattr(entailment, "score_pairs", fake_nli)
    evidence = pd.DataFrame({"claim_id": ["c1", "c1", "c2"], "passage": ["a yes", "b no", "z maybe"]})
    statements = pd.DataFrame({"key": ["x", "y"], "claim_id": ["c1", "c2"], "statement": ["a thing", "a thing"]})
    scores = entailment.score_statements(statements, evidence, cfg)
    assert scores.values.tolist() == [["x", 1.0, 0.9], ["y", 0.0, 0.0]]  # the highest of each, over all evidence
    with pytest.raises(ValueError, match="No evidence"):
        entailment.score_statements(statements.assign(claim_id="c9"), evidence, cfg)

    posts = pd.DataFrame({"claim_id": ["c1", "c2"], "text": ["a thing", "a thing"]})
    folder = cfg["paths"]["processed"]
    folder.mkdir()
    scores.assign(claim_id=["c1", "c2"]).drop(columns="key").to_csv(folder / entailment.CLAIM_FILE, index=False)
    scores.assign(key=entailment.post_key(posts)).to_csv(folder / entailment.POST_FILE, index=False)
    joined = entailment.add_entailment(posts, cfg)
    assert joined["contradiction"].tolist() == joined["claim_contradiction"].tolist() == [0.9, 0]
    with pytest.raises(ValueError, match="matched"):
        entailment.add_entailment(posts.assign(text="edited"), cfg)


def test_contradiction_means_fake():
    scores = pd.DataFrame({"entailment": [0.9, 0.1, 0.0], "contradiction": [0.0, 0.8, 0.0]})
    result = entailment.evaluate(scores, pd.Series([0, 1, 1]))
    assert result["accuracy"] == pytest.approx(2 / 3)  # no evidence either way is not called fake
    assert result["auc"] == 1


# --- stance -----------------------------------------------------------------

def stance_data(n_posts=60):
    posts = pd.DataFrame({"post_id": range(n_posts), "label": [0, 1] * (n_posts // 2), "story_id": [f"s{i // 3}" for i in range(n_posts)]})
    posts["text"] = "post " + posts["post_id"].astype(str)
    comments = pd.DataFrame({"post_id": np.repeat(range(n_posts - 1), 4), "stance": STANCES * (n_posts - 1)})  # the last post has none
    return posts, comments.assign(text="c")


@pytest.mark.parametrize("strategy", ["random", "event"])
def test_stance_never_comes_from_a_network_that_saw_the_post(cfg, strategy):
    posts, comments = stance_data()
    _, val, test = split(posts, cfg, 0, strategy)
    trained = []

    def fit_predict(train_posts, held_ids):
        assert not set(train_posts["post_id"]) & (set(held_ids) | set(val["post_id"]) | set(test["post_id"]))
        if strategy == "event":
            assert not set(train_posts["story_id"]) & set(posts.set_index("post_id")["story_id"][held_ids])
        trained.append(len(train_posts))
        rows = np.flatnonzero(comments["post_id"].isin(held_ids))
        return rows, np.full((len(rows), 4), 0.25)

    assert not np.isnan(stance.out_of_fold(posts, comments, fit_predict, cfg, 0, strategy)).any()
    assert len(trained) == 1 + cfg["stance"]["inner_folds"]


def test_posts_without_comments_have_missing_shares():
    posts, comments = stance_data()
    table = stance.add_comment_totals(posts, comments)
    assert table.filter(like="human_").iloc[0].tolist() == [0.25] * 4
    assert table.filter(like="human_").iloc[-1].isna().all()
    assert table["stance_total"].iloc[[0, -1]].tolist() == [4, 0]


def test_stance_network_learns_and_ignores_padding(cfg):
    import torch
    torch.manual_seed(0)
    labels = np.arange(200) % 4
    lengths = 2 + np.arange(200) % 7
    vectors = torch.randn(int(lengths.sum()), 8) * 0.1
    ends = np.cumsum(lengths)
    vectors[torch.as_tensor(ends - 1), torch.as_tensor(labels)] += 3  # the last token gives the stance away
    tokens = stance.TokenVectors(vectors.half(), lengths)
    settings = {**cfg["stance"], "hidden": 16, "batch_size": 20, "max_epochs": 15, "patience": 15, "learning_rate": 0.01}
    network = stance.train_network(tokens, labels, np.arange(150), np.arange(150, 200), settings, seed=0)
    together = stance.predict(network, tokens, np.arange(150, 200))
    assert (together.argmax(axis=1) == labels[150:]).mean() > 0.9
    alone = np.concatenate([stance.predict(network, tokens, np.array([i])) for i in range(150, 200)])
    np.testing.assert_allclose(together, alone, atol=1e-4)  # padding in a batch changes nothing


def test_batches_use_every_comment_once_and_change_each_epoch():
    import torch
    torch.manual_seed(0)
    lengths = torch.arange(100) % 30
    first, second = (stance.shuffled_batches(torch.arange(10, 100), lengths, 8) for _ in range(2))
    assert sorted(torch.cat(first).tolist()) == sorted(torch.cat(second).tolist()) == list(range(10, 100))
    assert [b.tolist() for b in first] != [b.tolist() for b in second]


class WordTokenizer:
    """Stands in for the real tokenizer: one number per word."""
    bos_token_id, eos_token_id = 1, 2

    def __call__(self, texts, add_special_tokens, truncation, max_length):
        return {"input_ids": [[3 + len(w) for w in t.split()][:max_length] for t in texts]}

    def pad(self, batch, return_tensors):
        import torch
        from transformers import BatchEncoding
        ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(i) for i in batch["input_ids"]], batch_first=True)
        return BatchEncoding({"input_ids": ids, "attention_mask": (ids > 0).long()})


def test_exported_model_gives_the_same_answers_as_in_training(cfg, monkeypatch):
    import torch
    import transformers
    torch.manual_seed(0)
    small = transformers.XLMRobertaConfig(
        vocab_size=50, hidden_size=8, num_hidden_layers=1, num_attention_heads=2, intermediate_size=8, pad_token_id=0
    )
    language_model = transformers.XLMRobertaModel(small).eval()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: WordTokenizer())
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", lambda *a, **k: language_model)
    cfg["device"] = "cpu"
    cfg["stance"] = {**cfg["stance"], "max_epochs": 2, "hidden": 4, "stop_folds": 2}
    posts, comments = stance_data(20)
    comments["text"] = [f"word {'x' * (i % 9 + 1)} {'more ' * (i % 4)}".strip() for i in range(len(comments))]
    cfg["paths"]["processed"].mkdir(), cfg["paths"]["results"].mkdir()
    posts.to_csv(cfg["paths"]["processed"] / "posts.csv", index=False)
    comments.to_csv(cfg["paths"]["processed"] / "comments.csv", index=False)
    with pytest.raises(FileNotFoundError, match="run.py stance"):
        export.export_stance(cfg)
    pd.DataFrame({"split": ["event"], "seed": [0], "macro_f1": [0.5], "accuracy": [0.6], "commonest_label_accuracy": [0.4]}).to_csv(
        cfg["paths"]["results"] / "stance_runs.csv", index=False)
    folder = export.export_stance(cfg)
    assert "| event | 0.500 | 0.600 | 0.400 |" in (folder / "README.md").read_text(encoding="utf-8")

    model = export.stance_model.StancePredictor.load(folder, device="cpu")
    mine = comments[comments["post_id"] == 3]
    answers = model.predict(posts["text"][3], mine["text"].tolist(), batch_size=3)
    tokens = stance.encode_comments(comments, posts, cfg)
    expected = stance.predict(model.network, tokens, mine.index.to_numpy())
    np.testing.assert_allclose([[a["probabilities"][s] for s in STANCES] for a in answers], expected, atol=1e-3)
    assert model.summarise("a post", [])["agree"] is None and model.predict("a post", []) == []
    with pytest.raises(TypeError):
        model.predict("a post", "one comment")


def test_old_stance_results_are_not_reused(cfg):
    posts, comments = stance_data()
    path = stance.feature_path(posts, comments, cfg, 0, "event")
    assert path == stance.feature_path(posts, comments, cfg, 0, "event")
    assert path != stance.feature_path(posts, comments.assign(text="edited"), cfg, 0, "event")
    assert path != stance.feature_path(posts, comments, {**cfg, "stance": {**cfg["stance"], "dropout": 0.5}}, 0, "event")
    with pytest.raises(FileNotFoundError, match="run.py stance"):
        stance.load_stance(posts, comments, cfg, 0, "event")


# --- fusion -----------------------------------------------------------------

def test_title_is_never_cut_by_comments():
    posts = pd.DataFrame({"post_id": [1, 2], "text": ["a bb ccc", "word " * 600]})
    comments = pd.DataFrame({"post_id": [1, 1, 2], "text": ["dddd " * 600, "e", "f"]})
    short, long = fusion.text_inputs(WordTokenizer(), posts, comments, "title_comments")
    assert short[:7] == [1, 4, 5, 6, 2, 2, 7] and len(short) == len(long) == 512
    assert len(fusion.text_inputs(WordTokenizer(), posts, comments, "title_comments", 256)[0]) == 256
    assert fusion.text_inputs(WordTokenizer(), posts, comments, "title")[0] == [1, 4, 5, 6, 2]


def test_numeric_features_learn_only_from_training_rows():
    features = pd.DataFrame({"a": [1.0, 3.0, np.nan, 1000.0]})
    table = fusion.numeric_table(features, np.array([0, 1, 2]), 4)
    changed = fusion.numeric_table(features.assign(a=[1.0, 3.0, np.nan, -5.0]), np.array([0, 1, 2]), 4)
    np.testing.assert_array_equal(table[:3], changed[:3])
    assert table[2, 0] == pytest.approx(0)  # the gap got the training median


@pytest.mark.parametrize("settings", ["fusion", "fusion_tuned"])
@pytest.mark.parametrize("source", ["text", "numeric"])
def test_fusion_learns_from_each_input_and_ignores_padding(cfg, source, settings):
    import torch
    torch.manual_seed(0)
    labels, lengths = np.arange(160) % 2, 3 + np.arange(160) % 7
    vectors, numeric = torch.randn(int(lengths.sum()), 8), torch.randn(160, 3)
    if source == "text":
        vectors[torch.as_tensor(np.cumsum(lengths) - 2), 0] += torch.as_tensor(labels) * 8.0
    else:
        numeric[:, 1] += torch.as_tensor(labels) * 6.0
    tokens = stance.TokenVectors(vectors.half(), lengths)
    network, f1, _ = fusion.train_network(tokens, numeric, labels, np.arange(100), np.arange(100, 130), cfg[settings], seed=0)
    rows = np.arange(130, 160)
    together = fusion.predict(network, tokens, numeric, rows)
    assert ((together > 0.5) == labels[rows]).mean() > 0.85
    alone = np.concatenate([fusion.predict(network, tokens, numeric, rows[[i]]) for i in range(30)])
    np.testing.assert_allclose(together, alone, atol=1e-4)


def test_fusion_run_can_be_continued(cfg, monkeypatch):
    import torch
    monkeypatch.setattr(fusion, "load_tokenizer", lambda cfg: WordTokenizer())
    encoded = []

    def fake_encode(inputs, tokenizer, cfg, layers):
        encoded.append(len(inputs))
        return stance.TokenVectors(torch.randn(sum(map(len, inputs)), 8).half(), [len(i) for i in inputs])

    monkeypatch.setattr(fusion, "encode_inputs", fake_encode)
    monkeypatch.setattr(sentiment, "score_texts", fake_scores)
    monkeypatch.setattr("src.features.CLICKBAIT", ["shocking"])
    cfg["fusion"] = {**cfg["fusion"], "max_epochs": 1}
    cfg["fusion_experiments"] = {"a": {"text": "title", "features": []}, "b": {"text": "title_comments", "features": ["title"]},
                                 "c": {"settings": "fusion_tuned", "text": "title", "features": []}}
    cfg["fusion_tuned"] = {**cfg["fusion_tuned"], "max_epochs": 1}
    prepare(cfg)
    sentiment.save_title_sentiment(load_table(cfg, "posts"), cfg)
    first = fusion.run_fusion(cfg)
    pd.testing.assert_frame_equal(first, fusion.run_fusion(cfg))
    assert encoded == [200, 200, 200]  # the second run only read saved results
    saved = pd.read_csv(cfg["paths"]["results"] / "fusion_predictions.csv")
    assert set(saved["experiment"]) == {"a", "b", "c"} and set(saved["split"]) == {"random", "event"}


# --- comparison -------------------------------------------------------------

def comparison_data(cfg, n_posts=120):
    posts, _ = stance_data(n_posts)
    posts["event_id"] = posts["story_id"]
    cfg["seeds"] = list(range(5))
    rows = []
    for strategy in ("random", "event"):
        for seed in cfg["seeds"]:
            test = split(posts, cfg, seed, strategy)[2]
            for name, wrong_every in [("keepup", 10), ("weak", 2)]:
                guess = test["label"].where(test["post_id"] % wrong_every != 0, 1 - test["label"])
                rows.append(pd.DataFrame({
                    "split": strategy, "experiment": name, "seed": seed, "post_id": test["post_id"], "label": test["label"], "guess": guess,
                }))
    return posts, pd.concat(rows, ignore_index=True)


def test_pooled_scores_and_story_intervals(cfg, monkeypatch):
    from sklearn.metrics import f1_score
    monkeypatch.setattr(compare, "REPEATS", 300)
    posts, table = comparison_data(cfg)
    pooled, samples = compare.pooled_scores(table, posts, cfg)
    for key, part in table.groupby(["split", "experiment"]):
        assert pooled[key] == pytest.approx(f1_score(part["label"], part["guess"], average="macro"))
        low, high = compare.interval(samples[key])
        assert low < pooled[key] < high
    low, _ = compare.interval(samples["event", "keepup"] - samples["event", "weak"])
    assert low > 0  # a large, steady difference is recognised
    with pytest.raises(ValueError, match="full sets"):
        compare.pooled_scores(table, posts, {**cfg, "seeds": [0, 1]})


def test_models_must_be_tested_on_the_same_posts(cfg):
    posts, table = comparison_data(cfg)
    compare.check_same_posts(table, posts, cfg)
    with pytest.raises(ValueError, match="not tested"):
        compare.check_same_posts(table.iloc[1:], posts, cfg)
    with pytest.raises(ValueError, match="labels"):
        compare.check_same_posts(table.assign(label=1 - table["label"]), posts, cfg)


def test_event_label_baseline_uses_training_labels_only(cfg):
    posts, _ = comparison_data(cfg)
    posts["label"] = posts["story_id"].str[1:].astype(int) % 2  # every event has one label
    result = compare.event_label_baseline(posts, cfg)
    right = (result["guess"] == result["label"]).groupby(result["split"]).mean()
    assert right["random"] > 0.9  # most events were seen, so their label is known
    assert right["event"] < 0.7  # unseen events: only the overall commonest label is left


# --- splitting and training -------------------------------------------------

def check_splits(posts, cfg):
    for strategy in ("random", "event"):
        tested = []
        for seed in range(cfg["split"]["folds"]):
            train, val, test = split(posts, cfg, seed, strategy)
            for key in ["post_id"] + (["story_id", "event_id", "text"] if strategy == "event" else []):
                a, b, c = (set(part[key]) for part in (train, val, test))
                assert not (a & b or a & c or b & c), (strategy, seed, key)
            assert len(train) + len(val) + len(test) == len(posts)
            assert all(part["label"].nunique() == 2 for part in (train, val, test))
            tested += test["post_id"].tolist()
        assert sorted(tested) == sorted(posts["post_id"])  # every post is tested exactly once


def test_splits_on_small_data(cfg):
    prepare(cfg)
    check_splits(load_table(cfg, "posts"), cfg)
    with pytest.raises(ValueError, match="strategy"):
        split(load_table(cfg, "posts"), cfg, 0, "evnt")


def fake_scores(texts, *args):
    return [len(t) % 7 / 7 for t in texts]


def test_summary_shows_mean_and_spread_over_seeds():
    runs = pd.DataFrame({"split": "event", "experiment": "a", "seed": [0, 1, 2], "test_f1": [0.5, 0.6, 0.7], "test_accuracy": 0.5})
    row = summarise(runs).loc[("event", "a")]
    assert row[["test_f1_mean", "test_f1_std", "test_f1_var"]].tolist() == pytest.approx([0.6, 0.1, 0.01])


def test_full_run(cfg, monkeypatch):
    # The small workbook repeats one value in most columns, so only text and title features vary.
    cfg["experiments"] = {"text": ["text"], "both": ["text", "title"]}
    monkeypatch.setattr(sentiment, "score_texts", fake_scores)
    monkeypatch.setattr("src.features.CLICKBAIT", ["shocking"])
    prepare(cfg)
    sentiment.save_title_sentiment(load_table(cfg, "posts"), cfg)
    summary = run_experiments(cfg)
    saved = pd.read_csv(cfg["paths"]["results"] / "predictions.csv")
    assert saved.groupby(["split", "experiment", "seed"]).ngroups == 2 * 3 * 2
    assert set(summary.index) == {(s, e) for s in ("random", "event") for e in [*cfg["experiments"], "majority_baseline"]}
    assert (cfg["paths"]["results"] / "runs.csv").exists()


# --- the real dataset (skipped when data/raw is absent) ---------------------

REAL = load_config("config.yaml")


@pytest.mark.skipif(not (REAL["paths"]["raw"] / WORKBOOK).exists(), reason="real data not available")
def test_real_dataset(tmp_path):
    cfg = {**REAL, "paths": {**REAL["paths"], "processed": tmp_path}}
    prepare(cfg)
    posts, comments, claims = (load_table(cfg, n) for n in ("posts", "comments", "claims"))
    assert (len(posts), len(claims), posts["label"].sum()) == (1024, 188, 537)
    assert 69_000 < len(comments) <= 69_314
    evidence = load_evidence(cfg)
    assert len(evidence) == 11_974 and claims["gold_evidence"].isin(evidence.index).all()
    check_splits(posts, cfg)
