import pandas as pd
import pytest

from finsent.data.dedup import UnionFind, diff_hints, meets_threshold, near_dup_pairs, similarity
from finsent.data.fiqa_labels import FiqaLabelConfig, label_group, parse_score, score_to_label
from finsent.data.normalize import normalize_text
from finsent.data.splits import make_splits, make_subset

CFG = FiqaLabelConfig()


# ---------------------------------------------------------------- normalization


def test_normalize_nfkc_casefold_whitespace():
    assert normalize_text("  ＡＢＣ\tCorp \n  Rose  ") == "abc corp rose"
    assert normalize_text("Straße") == "strasse"  # casefold, not lower


# ---------------------------------------------------------------- FiQA labels


@pytest.mark.parametrize("score,label", [(-0.1, "neutral"), (0.1, "neutral"), (0.0, "neutral"),
                                         (-0.1001, "negative"), (0.1001, "positive"), (-1.0, "negative"), (1.0, "positive")])
def test_score_boundaries(score, label):
    assert score_to_label(score, 0.1) == label


def test_parse_score():
    assert parse_score("-0.374") == -0.374
    assert parse_score(" 0.1 ") == 0.1
    assert parse_score("abc") is None and parse_score(None) is None and parse_score("nan") is None


def ann(target, score):
    return {"target_norm": target, "score_raw": score}


def test_single_target_one_annotation():
    r = label_group([ann("aapl", "0.5")], ["post"], CFG)
    assert r["ok"] and r["label"] == "positive" and r["is_primary"] and r["is_one_annotation"] and not r["is_multi_target_agree"]


def test_identical_annotations_merged_still_primary_but_not_one_annotation():
    r = label_group([ann("aapl", "0.5"), ann("aapl", "0.50")], ["post", "post"], CFG)
    assert r["ok"] and r["n_raw_annotations"] == 2 and r["n_unique_annotations"] == 1
    assert r["is_primary"] and not r["is_one_annotation"]


def test_multi_target_agree():
    r = label_group([ann("aapl", "0.3"), ann("msft", "0.8")], ["headline"], CFG)
    assert r["ok"] and r["n_targets"] == 2 and r["is_multi_target_agree"] and not r["is_primary"]


@pytest.mark.parametrize("anns,types,reason", [
    ([], ["post"], "no_annotation"),
    ([ann("a", "1.5")], ["post"], "invalid_score"),
    ([ann("a", "x")], ["post"], "invalid_score"),
    ([ann("a", "0.5")], ["post", "headline"], "text_type_conflict"),
    ([ann("a", "0.5"), ann("b", "-0.5")], ["headline"], "label_conflict"),
    ([ann("a", "0.5"), ann("a", "0.05")], ["headline"], "label_conflict"),
])
def test_rejections(anns, types, reason):
    r = label_group(anns, types, CFG)
    assert not r["ok"] and r["reason"] == reason


# ---------------------------------------------------------------- dedup


def test_similarity_definition():
    assert similarity("abcdefghij", "abcdefghiX") == pytest.approx(0.9)
    assert meets_threshold("abcdefghij", "abcdefghiX", 0.90)  # exactly at the boundary
    assert not meets_threshold("abcdefghij", "abcdefghXY", 0.90)


def test_near_dup_pairs_within_and_cross():
    texts = ["profit rose 5 % in q1", "profit rose 6 % in q1", "completely different sentence here", "profit rose 5 % in q1"]
    pairs = near_dup_pairs(texts, None, 0.9)
    assert (0, 1) in {(i, j) for i, j, _ in pairs}
    assert all(texts[i] != texts[j] for i, j, _ in pairs)  # identical texts are not candidates
    cross = near_dup_pairs(["profit rose 6 % in q1"], texts, 0.9)
    assert {j for _, j, _ in cross} == {0, 3}


def test_diff_hints():
    h = diff_hints("sales did not increase", "sales did increase")
    assert h["negation_differs"] and not h["numbers_differ"]
    assert diff_hints("rose 5 %", "rose 15 %")["numbers_differ"]


def test_union_find_transitive():
    uf = UnionFind(["a", "b", "c", "d"])
    uf.union("a", "b")
    uf.union("b", "c")
    comps = sorted(sorted(c) for c in uf.components())
    assert comps == [["a", "b", "c"], ["d"]]


# ---------------------------------------------------------------- splits


def toy_frame(n=400):
    labels = (["neutral"] * 6 + ["positive"] * 3 + ["negative"] * 1) * (n // 10)
    return pd.DataFrame({"sample_id": [f"pb_{i:05d}" for i in range(n)], "label": labels})


def test_splits_deterministic_stratified_disjoint():
    df = toy_frame()
    ratios = {"train": 0.8, "val": 0.1, "test": 0.1}
    s1 = make_splits(df, "sample_id", "label", ratios, 42)
    s2 = make_splits(df.sample(frac=1, random_state=0), "sample_id", "label", ratios, 42)
    assert (s1.values == s2.reindex(df.index).values).all()  # input order does not matter
    assert s1.value_counts().to_dict() == {"train": 320, "val": 40, "test": 40}
    for split in ("train", "val", "test"):
        share = df[s1 == split]["label"].value_counts(normalize=True)
        assert share["neutral"] == pytest.approx(0.6, abs=0.03)


def test_subset_inside_train_and_stratified():
    df = toy_frame()
    df["split"] = make_splits(df, "sample_id", "label", {"train": 0.8, "val": 0.1, "test": 0.1}, 42)
    train = df[df["split"] == "train"]
    sub = make_subset(train, "sample_id", "label", 0.25, 42)
    assert sub <= set(train["sample_id"]) and len(sub) == 80
    assert sub == make_subset(train, "sample_id", "label", 0.25, 42)
