"""Gap and hypothesis arithmetic on synthetic predictions with known answers."""

import numpy as np
import pandas as pd
import pytest

from finsent.analysis import secondary as sec
from finsent.analysis.gaps import (POLARITY_LABELS, POLARITY_SUBGROUPS, bootstrap_gaps, bootstrap_seed_gaps, compute_metrics,
                                   example_level, hypotheses, paired_gaps, polarity_view, summarize, two_level)
from finsent.analysis.tables import main_table, prediction_shares

LABELS = ["negative", "neutral", "positive"]


def synthetic_predictions(seeds=(42, 43)):
    rng = np.random.default_rng(0)
    pb = pd.DataFrame({"sample_id": [f"pb_{i:05d}" for i in range(90)], "eval_set": "pb_test", "text_type": "news",
                       "is_primary": "", "is_one_annotation": "", "is_multi_target_agree": "", "gold": LABELS * 30})
    fq = pd.DataFrame({"sample_id": [f"fiqa_{i:06d}" for i in range(120)], "eval_set": "fiqa",
                       "text_type": ["headline"] * 60 + ["post"] * 60, "is_primary": True, "is_one_annotation": True,
                       "is_multi_target_agree": False, "gold": LABELS * 40})
    base = pd.concat([pb, fq], ignore_index=True)
    rows = []
    for seed in seeds:
        for fraction in (1.0, 0.25):
            for strategy in ("head_only", "lora"):
                for model in ("bert", "finbert"):
                    d = base.copy()
                    # finbert is always right; bert is right except on posts (and a random 10% elsewhere)
                    wrong = (d["text_type"] == "post") if model == "bert" else np.zeros(len(d), bool)
                    if model == "bert":
                        wrong = wrong | (rng.random(len(d)) < 0.1)
                    d["pred"] = np.where(wrong, d["gold"].map({"negative": "neutral", "neutral": "positive", "positive": "negative"}), d["gold"])
                    for label in LABELS:  # probabilities that agree with pred
                        d[f"p_{label}"] = np.where(d["pred"] == label, 0.8, 0.1)
                    d["run_id"] = f"{model}_{fraction}_{strategy}_{seed}"
                    d["model"], d["fraction"], d["strategy"], d["seed"] = model, fraction, strategy, seed
                    rows.append(d)
    return pd.concat(rows, ignore_index=True)


def test_gaps_and_hypotheses():
    pred = synthetic_predictions()
    metrics = compute_metrics(pred, min_support=10)
    gaps = paired_gaps(metrics, "finbert", "bert")
    assert (gaps[gaps["subgroup"] != "all"]["macro_f1_treatment"] == 1.0).all()
    post = gaps[gaps["subgroup"] == "primary_post"]
    assert (post["macro_f1_baseline"] == 0.0).all() and np.allclose(post["gap"], 1.0)
    boot = bootstrap_gaps(pred, "finbert", "bert", 30, 0)
    summary = summarize(gaps, boot, 0.95)
    row = summary[(summary["subgroup"] == "primary_post") & (summary["strategy"] == "head_only") & (summary["fraction"] == 1.0)].iloc[0]
    assert row["n_seeds"] == 2 and row["gap_mean"] == pytest.approx(1.0) and row["gap_ci_low"] == pytest.approx(1.0)
    hyp = hypotheses(gaps, boot, [0.25, 1.0], 0.95).set_index("id")
    assert hyp.loc["H1", "estimate"] > 0
    assert hyp.loc["H2", "estimate"] > 0.5  # posts gap much larger than headlines here, i.e. H2 direction NOT met
    assert hyp.loc["H2", "direction_as_expected"] is False or hyp.loc["H2", "direction_as_expected"] == False  # noqa: E712
    assert set(hyp.index) == {"H1", "H2", "H3_pb", "H3_fiqa", "H4_f100", "H4_f025"}
    # decision rule: direction as expected, CI excludes 0, same sign in every seed
    assert hyp.loc["H1", "same_sign_all_seeds"] == True and hyp.loc["H1", "supported"] == True  # noqa: E712
    assert hyp.loc["H2", "supported"] == False  # noqa: E712


def test_polarity_view_and_two_class_f1():
    sk = pytest.importorskip("sklearn.metrics")
    pred = pd.DataFrame({
        "run_id": "r", "model": "bert", "fraction": 1.0, "strategy": "head_only", "seed": 42,
        "sample_id": [f"pb_{i:05d}" for i in range(6)], "eval_set": "pb_test", "text_type": "news",
        "is_primary": "", "is_one_annotation": "", "is_multi_target_agree": "",
        "gold": ["negative", "negative", "neutral", "positive", "positive", "positive"],
        "pred": ["neutral", "negative", "neutral", "neutral", "neutral", "negative"],
        "p_negative": [0.4, 0.8, 0.1, 0.2, 0.3, 0.6],
        "p_neutral": [0.5, 0.1, 0.8, 0.5, 0.6, 0.3],
        "p_positive": [0.1, 0.1, 0.1, 0.3, 0.1, 0.1],
    })
    pol = polarity_view(pred)
    assert pol["sample_id"].tolist() == ["pb_00000", "pb_00001", "pb_00003", "pb_00004", "pb_00005"]
    assert pol["pred"].tolist() == ["negative", "negative", "positive", "negative", "negative"]
    m = compute_metrics(pol, 1, POLARITY_SUBGROUPS, POLARITY_LABELS)
    assert len(m) == 1 and "f1_neutral" not in m.columns
    gold, guess = [0, 0, 1, 1, 1], [0, 0, 1, 0, 0]
    assert m.iloc[0]["macro_f1"] == pytest.approx(sk.f1_score(gold, guess, average="macro", labels=[0, 1], zero_division=0))
    assert m.iloc[0]["support_negative"] == 2 and m.iloc[0]["support_positive"] == 3


def test_polarity_pipeline_and_tables():
    pred = synthetic_predictions()
    pol = polarity_view(pred)
    metrics = compute_metrics(pol, 1, POLARITY_SUBGROUPS, POLARITY_LABELS)
    assert set(metrics["subgroup"]) == {"all", "primary", "primary_headline", "primary_post"}
    assert (metrics[metrics["model"] == "finbert"]["macro_f1"] == 1.0).all()
    gaps = paired_gaps(metrics, "finbert", "bert")
    boot = bootstrap_gaps(pol, "finbert", "bert", 20, 0, POLARITY_SUBGROUPS, POLARITY_LABELS)
    summary = summarize(gaps, boot, 0.95)
    hyp = hypotheses(gaps, boot, [0.25, 1.0], 0.95).set_index("id")
    assert hyp.loc["H1", "estimate"] > 0 and not np.isnan(hyp.loc["H1", "ci_low"])
    md, _ = main_table(summary, "bert", "finbert", metric="Polarity", markers=False)
    assert md.rstrip().splitlines()[-1].startswith("Polarity.") and "**H1" not in md
    shares = prediction_shares(pred)
    row = shares[(shares["eval_set"] == "FiQA posts") & (shares["model"] == "bert") & (shares["fraction"] == 1.0)
                 & (shares["strategy"] == "head_only")].iloc[0]
    assert row["n_seeds"] == 2 and row["gold_neutral"] == pytest.approx(1 / 3)
    assert row[["pred_negative", "pred_neutral", "pred_positive"]].sum() == pytest.approx(1.0)


def test_two_level_bootstrap():
    pred = synthetic_predictions(seeds=(42, 43, 44))
    per_seed = bootstrap_seed_gaps(pred, "finbert", "bert", 25, 0)
    key = ("pb_test", "all", 1.0, "head_only")
    seeds, m = per_seed[key]
    assert seeds == (42, 43, 44) and m.shape == (3, 25)
    assert np.array_equal(example_level(per_seed)[key], bootstrap_gaps(pred, "finbert", "bert", 25, 0)[key])
    two = two_level(per_seed, 0)
    assert two[key].shape == (25,) and np.array_equal(two[key], bootstrap_gaps(pred, "finbert", "bert", 25, 0, rule="two_level")[key])
    assert not np.array_equal(two[key], example_level(per_seed)[key])  # seeds are resampled too
    one = bootstrap_seed_gaps(synthetic_predictions(seeds=(42,)), "finbert", "bert", 25, 0)
    assert np.array_equal(two_level(one, 0)[key], example_level(one)[key])  # one seed: nothing to resample


def test_round2_hypotheses_trend_and_rule():
    fractions = [0.05, 0.1, 0.25, 0.5, 1.0]
    rows, boot = [], {}
    for es, sg in (("pb_test", "all"), ("fiqa", "primary"), ("fiqa", "primary_post"), ("fiqa", "primary_headline")):
        for f in fractions:
            for seed, shift in ((42, 0.01), (43, -0.01)):  # the gap grows by 0.02 per unit of -ln(fraction)
                rows.append({"eval_set": es, "subgroup": sg, "fraction": f, "strategy": "head_only", "seed": seed, "gap": 0.05 - 0.02 * np.log(f) + shift})
            boot[(es, sg, f, "head_only")] = 0.05 - 0.02 * np.log(f) + np.linspace(-0.001, 0.001, 11)
    hyp = hypotheses(pd.DataFrame(rows), boot, fractions, 0.95, which="round2", rule="two_level").set_index("id")
    assert list(hyp.index) == ["H1", "H2", "H3_pb", "H3_fiqa", "H4_f100", "H4_f025", "B8_pb", "B8_fiqa"]
    assert hyp.loc["H3_pb", "estimate"] == pytest.approx(-0.02) and hyp.loc["H3_pb", "ci_high"] == pytest.approx(-0.02)
    assert hyp.loc["H3_pb", "supported"] == True and hyp.loc["H3_pb", "role"] == "confirmatory"  # noqa: E712
    assert hyp.loc["H1", "supported"] == True  # noqa: E712  (two_level: sign + CI; s43 and s42 need not agree)
    assert hyp.loc["H4_f100", "n_seeds"] == 0 and hyp.loc["B8_pb", "role"] == "secondary"  # no LoRA / MLP rows here
    old = hypotheses(pd.DataFrame(rows), boot, [0.05, 1.0], 0.95).set_index("id")  # round-1 set: 5% vs 100%
    assert old.loc["H3_pb", "estimate"] == pytest.approx(-0.02 * np.log(0.05)) and "role" not in old.columns


def test_prior_correction_pieces():
    rng = np.random.default_rng(0)
    source, target = np.array([0.2, 0.6, 0.2]), np.array([0.45, 0.1, 0.45])
    means = np.eye(3) * 2.0

    def sample(prior, n):
        y = rng.choice(3, size=n, p=prior)
        x = means[y] + rng.normal(size=(n, 3))
        logp = -0.5 * ((x[:, None, :] - means[None]) ** 2).sum(axis=2) + np.log(source)  # exact posterior under the source prior
        return y, logp

    y_val, z_val = sample(source, 30000)
    assert sec.fit_temperature(z_val * 3.0, y_val) == pytest.approx(3.0, rel=0.15)  # overconfident by a factor 3
    _, z_t = sample(target, 6000)
    p = np.exp(z_t - z_t.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
    assert np.allclose(sec.em_prior(p, source), target, atol=0.03)

    labels = np.array(LABELS)
    def frame(eval_set, y, z, text_type):
        pr = np.exp(z - z.max(axis=1, keepdims=True)); pr /= pr.sum(axis=1, keepdims=True)
        d = pd.DataFrame({"run_id": "r", "model": "bert", "fraction": 1.0, "strategy": "head_only", "seed": 42, "eval_set": eval_set,
                          "sample_id": [f"{eval_set}_{i}" for i in range(len(y))], "text_type": text_type, "gold": labels[y], "pred": labels[pr.argmax(axis=1)]})
        for i, label in enumerate(LABELS):
            d[f"p_{label}"] = pr[:, i]
        return d
    y_t, z_t = sample(target, 3000)
    pred = pd.concat([frame("pb_val", y_val, z_val, "news"), frame("fiqa", y_t, z_t, "post")], ignore_index=True)
    em, oracle, est = sec.prior_correction(pred, {(1.0, 42): source})
    acc = lambda d: (d["gold"] == d["pred"]).mean()  # noqa: E731
    before = acc(pred[pred["eval_set"] == "fiqa"])
    assert len(em) == 3000 and set(em["eval_set"]) == {"fiqa"}
    assert acc(em) > before + 0.03 and acc(oracle) > before + 0.03  # removing a pure prior shift helps
    assert est.iloc[0]["temperature"] == pytest.approx(1.0, abs=0.1) and est.iloc[0]["em_neutral"] == pytest.approx(0.1, abs=0.04)


def test_band_spearman_and_allagree(tmp_path):
    sp = pytest.importorskip("scipy.stats")
    a, b = np.array([0.1, 0.4, 0.4, -0.2, 0.9]), np.array([1.0, 3.0, 2.0, 2.0, 5.0])
    assert sec.spearman(a, b) == pytest.approx(sp.spearmanr(a, b)[0])
    manifest = pd.DataFrame({"sample_id": ["f1", "f2", "f3", "p1", "p2"], "source": ["fiqa"] * 3 + ["phrasebank"] * 2,
                             "scores": ["0.15", "0.07;0.3", "-0.5", "", ""], "mean_score": [0.15, 0.185, -0.5, np.nan, np.nan],
                             "text": ["a", "b", "c", "Profit  ROSE .", "Sales fell ."]})
    pred = pd.DataFrame({"sample_id": ["f1", "f2", "f3", "p1", "p2"], "eval_set": ["fiqa"] * 3 + ["pb_test"] * 2,
                         "gold": ["positive", "positive", "negative", "positive", "negative"], "p_positive": [0.6, 0.5, 0.1, 0.7, 0.2],
                         "p_negative": [0.1, 0.2, 0.8, 0.1, 0.6]})
    assert band_gold(pred, manifest, 0.1) == {"f1": "positive", "f3": "negative", "p1": "positive", "p2": "negative"}  # f2: neutral vs positive
    assert band_gold(pred, manifest, 0.05) == {"f1": "positive", "f2": "positive", "f3": "negative", "p1": "positive", "p2": "negative"}
    assert band_gold(pred, manifest, 0.2)["f1"] == "neutral"
    fr = sec.spearman_frame(pred, manifest)
    assert fr["model_score"].tolist() == pytest.approx([0.5, 0.3, -0.7]) and fr["gold_score"].tolist() == [0.15, 0.185, -0.5]
    import zipfile
    zp = tmp_path / "pb.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("X/Sentences_AllAgree.txt", "profit rose .@positive\nSomething else@neutral\n".encode("latin-1"))
    ids = sec.allagree_ids(manifest, {"phrasebank": {"member": "X/Sentences_50Agree.txt"}}, zp)
    assert ids == {"p1"} and sec.allagree_view(pred, ids)["sample_id"].tolist() == ["p1"]


def band_gold(pred, manifest, band):
    d = sec.band_view(pred, manifest, band)
    return dict(zip(d["sample_id"], d["gold"]))
