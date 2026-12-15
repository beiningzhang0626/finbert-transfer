"""Per-run metrics, paired treatment-minus-baseline gaps, bootstrap CIs, and hypothesis contrasts.

Gap = macro-F1(treatment) - macro-F1(baseline), computed within one (fraction, strategy, seed) and one
evaluation subgroup, then averaged over seeds. The bootstrap resamples evaluation examples (one shared
resample per eval set, so every model, condition, and subgroup of that set sees the same draw); each
resample yields the seed-averaged gap, and contrasts between gaps are taken resample by resample. Round 2 uses a two-level bootstrap (seeds, then examples) instead.

The polarity view (exploratory, added after the first results) keeps only examples whose gold label is
negative or positive and predicts the larger of p(negative) and p(positive). It removes the neutral decision,
whose prior differs sharply between PhraseBank (59% neutral) and FiQA (5-12%), and asks only whether a model
ranks the correct polarity higher. Its metric is 2-class macro-F1 over {negative, positive}.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .. import LABELS
from ..evaluation.metrics import classification_metrics, macro_f1
from ..utils.io import as_bool

SUBGROUPS: list[tuple[str, str]] = [
    ("pb_test", "all"),
    ("fiqa", "primary"),
    ("fiqa", "primary_headline"),
    ("fiqa", "primary_post"),
    ("fiqa", "one_annotation"),
    ("fiqa", "multi_target_agree"),
]
POLARITY_LABELS: tuple[str, ...] = ("negative", "positive")
POLARITY_SUBGROUPS: list[tuple[str, str]] = [s for s in SUBGROUPS if s[1] in ("all", "primary", "primary_headline", "primary_post")]
CONDITION = ["fraction", "strategy", "seed"]


def polarity_view(pred: pd.DataFrame) -> pd.DataFrame:
    """Gold-non-neutral rows with `pred` replaced by the larger of p_negative and p_positive (ties -> negative)."""
    d = pred[pred["gold"].isin(POLARITY_LABELS)].copy()
    d["pred"] = np.where(d["p_positive"].astype(float) > d["p_negative"].astype(float), "positive", "negative")
    return d.reset_index(drop=True)


def subgroup_mask(df: pd.DataFrame, subgroup: str) -> np.ndarray:
    if subgroup == "all":
        return np.ones(len(df), dtype=bool)
    primary = as_bool(df["is_primary"]).to_numpy()
    if subgroup == "primary":
        return primary
    if subgroup == "primary_headline":
        return primary & (df["text_type"] == "headline").to_numpy()
    if subgroup == "primary_post":
        return primary & (df["text_type"] == "post").to_numpy()
    if subgroup == "one_annotation":
        return as_bool(df["is_one_annotation"]).to_numpy()
    if subgroup == "multi_target_agree":
        return as_bool(df["is_multi_target_agree"]).to_numpy()
    raise ValueError(f"unknown subgroup {subgroup!r}")


def _ids(labels: pd.Series, label_set: Sequence[str]) -> np.ndarray:
    ids = labels.map({label: i for i, label in enumerate(label_set)})
    if ids.isna().any():
        raise ValueError(f"labels outside {tuple(label_set)}: {sorted(set(labels[ids.isna()]))[:5]}")
    return ids.to_numpy(dtype=np.int64)


def compute_metrics(pred: pd.DataFrame, min_support: int = 10, subgroups: list[tuple[str, str]] = SUBGROUPS,
                    labels: Sequence[str] = LABELS) -> pd.DataFrame:
    """One row per (run, eval set, subgroup)."""
    rows = []
    for run_id, d in pred.groupby("run_id", sort=True):
        meta = d.iloc[0][["model", "fraction", "strategy", "seed"]].to_dict()
        for eval_set, subgroup in subgroups:
            e = d[d["eval_set"] == eval_set]
            sub = e[subgroup_mask(e, subgroup)] if len(e) else e
            if sub.empty:
                continue
            m = classification_metrics(_ids(sub["gold"], labels), _ids(sub["pred"], labels), labels)
            low = min(m[f"support_{label}"] for label in labels) < min_support
            rows.append({"run_id": run_id, **meta, "eval_set": eval_set, "subgroup": subgroup, **m, "low_class_support": low})
    return pd.DataFrame(rows)


def paired_gaps(metrics: pd.DataFrame, treatment: str, baseline: str) -> pd.DataFrame:
    keys = CONDITION + ["eval_set", "subgroup"]
    cols = keys + ["n", "macro_f1", "accuracy"]
    t = metrics[metrics["model"] == treatment][cols]
    b = metrics[metrics["model"] == baseline][cols]
    joined = b.merge(t, on=keys, suffixes=("_baseline", "_treatment"), how="inner")
    joined = joined.rename(columns={"n_baseline": "n"}).drop(columns="n_treatment")
    joined["gap"] = joined["macro_f1_treatment"] - joined["macro_f1_baseline"]
    return joined.sort_values(["eval_set", "subgroup", "strategy", "fraction", "seed"], ascending=[False, True, True, False, True]).reset_index(drop=True)


def bootstrap_seed_gaps(pred: pd.DataFrame, treatment: str, baseline: str, n_resamples: int, seed: int,
                        subgroups: list[tuple[str, str]] = SUBGROUPS, labels: Sequence[str] = LABELS,
                        score: tuple[str, str, Any] | None = None) -> dict[tuple, tuple[tuple, np.ndarray]]:
    """(eval_set, subgroup, fraction, strategy) -> (seeds, gaps[seed, resample]).

    Default metric: macro-F1 of `pred` against `gold` over `labels`. `score=(gold_col, pred_col, fn)` uses
    fn(gold_values, pred_values) on two numeric columns instead (e.g. a rank correlation).
    """
    out: dict[tuple, tuple[tuple, np.ndarray]] = {}
    if n_resamples <= 0:
        return out
    if score is None:
        n_labels = len(labels)
        gold_col, pred_col = "gold", "pred"
        encode = lambda s: _ids(s, labels)  # noqa: E731
        fn = lambda g, p: macro_f1(g, p, n_labels)  # noqa: E731
    else:
        gold_col, pred_col, fn = score
        encode = lambda s: s.to_numpy(dtype=float)  # noqa: E731
    for k, eval_set in enumerate(sorted(pred["eval_set"].unique())):
        d = pred[pred["eval_set"] == eval_set]
        samples = d.drop_duplicates("sample_id").sort_values("sample_id").reset_index(drop=True)
        ids, n = samples["sample_id"].to_numpy(), len(samples)
        gold = encode(samples[gold_col])
        preds = {}
        for (model, fraction, strategy, sd), g in d.groupby(["model", "fraction", "strategy", "seed"]):
            aligned = g.set_index("sample_id")[pred_col].reindex(ids)
            if aligned.isna().any():
                raise ValueError(f"{eval_set}: predictions of {model}/{fraction}/{strategy}/{sd} do not cover every sample")
            preds[(model, fraction, strategy, sd)] = encode(aligned)
        pairs = sorted({(f, st, sd) for (_, f, st, sd) in preds if (treatment, f, st, sd) in preds and (baseline, f, st, sd) in preds})
        idx = np.random.default_rng([seed, k]).integers(0, n, size=(n_resamples, n))
        for es, subgroup in subgroups:
            if es != eval_set:
                continue
            mask = subgroup_mask(samples, subgroup)
            if not mask.any():
                continue
            per_pair = {p: np.empty(n_resamples) for p in pairs}
            for b in range(n_resamples):
                sel = idx[b][mask[idx[b]]]
                g_gold = gold[sel]
                for p in pairs:
                    per_pair[p][b] = fn(g_gold, preds[(treatment, *p)][sel]) - fn(g_gold, preds[(baseline, *p)][sel])
            for f, st in sorted({(f, st) for f, st, _ in pairs}):
                cell = [p for p in pairs if p[:2] == (f, st)]
                out[(eval_set, subgroup, f, st)] = (tuple(p[2] for p in cell), np.vstack([per_pair[p] for p in cell]))
    return out


def example_level(per_seed: dict[tuple, tuple[tuple, np.ndarray]]) -> dict[tuple, np.ndarray]:
    """Round-1 bootstrap: seeds fixed, evaluation examples resampled -> seed-averaged gap per resample."""
    return {key: m.mean(axis=0) for key, (_, m) in per_seed.items()}


def two_level(per_seed: dict[tuple, tuple[tuple, np.ndarray]], seed: int) -> dict[tuple, np.ndarray]:
    """Seed-and-example bootstrap: resample b averages the gaps of seeds drawn with replacement.

    Conditions with the same seed list share the seed draw, so contrasts between them stay paired.
    """
    out, draws = {}, {}
    for key, (seeds, m) in per_seed.items():
        if seeds not in draws:
            draws[seeds] = np.random.default_rng([seed, len(seeds), 1]).integers(0, len(seeds), size=(m.shape[1], len(seeds)))
        out[key] = m[draws[seeds], np.arange(m.shape[1])[:, None]].mean(axis=1)
    return out


def bootstrap_gaps(pred: pd.DataFrame, treatment: str, baseline: str, n_resamples: int, seed: int,
                   subgroups: list[tuple[str, str]] = SUBGROUPS, labels: Sequence[str] = LABELS,
                   rule: str = "round1") -> dict[tuple, np.ndarray]:
    """(eval_set, subgroup, fraction, strategy) -> one seed-averaged gap per resample, for a decision rule.

    rule "round1": examples resampled. rule "two_level": seeds, then examples.
    """
    per_seed = bootstrap_seed_gaps(pred, treatment, baseline, n_resamples, seed, subgroups, labels)
    return two_level(per_seed, seed) if rule == "two_level" else example_level(per_seed)


def _ci(samples: np.ndarray | None, level: float) -> tuple[float, float]:
    if samples is None or len(samples) == 0:
        return (np.nan, np.nan)
    alpha = (1 - level) / 2
    return (float(np.quantile(samples, alpha)), float(np.quantile(samples, 1 - alpha)))


def _sd(x: pd.Series) -> float:
    return float(x.std(ddof=1)) if len(x) > 1 else np.nan


def summarize(gaps: pd.DataFrame, boot: dict[tuple, np.ndarray], ci_level: float) -> pd.DataFrame:
    rows = []
    for (eval_set, subgroup, fraction, strategy), g in gaps.groupby(["eval_set", "subgroup", "fraction", "strategy"], sort=False):
        lo, hi = _ci(boot.get((eval_set, subgroup, fraction, strategy)), ci_level)
        rows.append({
            "eval_set": eval_set, "subgroup": subgroup, "fraction": fraction, "strategy": strategy,
            "n_samples": int(g["n"].iloc[0]), "n_seeds": len(g),
            "baseline_f1_mean": g["macro_f1_baseline"].mean(), "baseline_f1_sd": _sd(g["macro_f1_baseline"]),
            "treatment_f1_mean": g["macro_f1_treatment"].mean(), "treatment_f1_sd": _sd(g["macro_f1_treatment"]),
            "gap_mean": g["gap"].mean(), "gap_sd": _sd(g["gap"]), "gap_ci_low": lo, "gap_ci_high": hi,
            "baseline_acc_mean": g["accuracy_baseline"].mean(), "treatment_acc_mean": g["accuracy_treatment"].mean(),
        })
    return pd.DataFrame(rows)


def hypothesis_specs(fractions: list[float], which: str = "round1") -> list[dict[str, Any]]:
    """Contrasts between gaps. `which`: "round1" (proposal H1-H4) or "round2" (README, round-2 plan)."""
    full = 1.0
    small = min(fractions) if fractions and min(fractions) < 1.0 else None
    specs = [
        {"id": "H1", "description": "gap on PhraseBank test (head-only, 100%)", "kind": "gap",
         "eval_set": "pb_test", "subgroup": "all", "strategy": "head_only", "fraction": full, "expected": "> 0"},
        {"id": "H2", "description": "gap(FiQA posts) - gap(FiQA headlines), primary set (head-only, 100%)", "kind": "subgroup_diff",
         "eval_set": "fiqa", "a": "primary_post", "b": "primary_headline", "strategy": "head_only", "fraction": full, "expected": "< 0"},
    ]
    if which == "round2":
        for tag, es, sg, name in (("pb", "pb_test", "all", "PhraseBank test"), ("fiqa", "fiqa", "primary", "FiQA primary")):
            specs.append({"id": f"H3_{tag}", "description": f"slope of the gap on ln(fraction) on {name} (head-only)", "kind": "trend",
                          "eval_set": es, "subgroup": sg, "strategy": "head_only", "expected": "< 0"})
        h4_fractions = [full, 0.25]
    else:
        if small is not None:
            tag = f"{round(small * 100)}%"
            specs += [
                {"id": "H3_pb", "description": f"gap({tag}) - gap(100%) on PhraseBank test (head-only)", "kind": "fraction_diff",
                 "eval_set": "pb_test", "subgroup": "all", "strategy": "head_only", "a": small, "b": full, "expected": "> 0"},
                {"id": "H3_fiqa", "description": f"gap({tag}) - gap(100%) on FiQA primary (head-only)", "kind": "fraction_diff",
                 "eval_set": "fiqa", "subgroup": "primary", "strategy": "head_only", "a": small, "b": full, "expected": "> 0"},
            ]
        h4_fractions = sorted({full, *([small] if small is not None else [])}, reverse=True)
    for f in h4_fractions:
        specs.append({"id": f"H4_f{round(f * 100):03d}", "description": f"gap(LoRA) - gap(head-only) on FiQA primary ({round(f * 100)}%)",
                      "kind": "strategy_diff", "eval_set": "fiqa", "subgroup": "primary", "fraction": f, "a": "lora", "b": "head_only", "expected": "!= 0"})
    if which == "round2":
        for s in specs:
            s["role"] = "confirmatory"
        for tag, es, sg, name in (("pb", "pb_test", "all", "PhraseBank test"), ("fiqa", "fiqa", "primary", "FiQA primary")):
            specs.append({"id": f"B8_{tag}", "description": f"gap(MLP head) - gap(linear head) on {name} (100%)", "kind": "strategy_diff",
                          "eval_set": es, "subgroup": sg, "fraction": full, "a": "head_only_mlp", "b": "head_only", "expected": "!= 0",
                          "role": "secondary"})
    return specs


def _per_seed(gaps: pd.DataFrame, eval_set: str, subgroup: str, fraction: float, strategy: str) -> pd.Series:
    g = gaps[(gaps["eval_set"] == eval_set) & (gaps["subgroup"] == subgroup) & (np.isclose(gaps["fraction"], fraction)) & (gaps["strategy"] == strategy)]
    return g.set_index("seed")["gap"]


def _boot(boot: dict, eval_set: str, subgroup: str, fraction: float, strategy: str) -> np.ndarray | None:
    for (es, sg, f, st), arr in boot.items():
        if es == eval_set and sg == subgroup and np.isclose(f, fraction) and st == strategy:
            return arr
    return None


def _terms(h: dict[str, Any], fractions: list[float]) -> list[tuple[float, str, float, str]]:
    """A hypothesis as a weighted sum of gap cells: (weight, subgroup, fraction, strategy)."""
    kind = h["kind"]
    if kind == "gap":
        return [(1.0, h["subgroup"], h["fraction"], h["strategy"])]
    if kind == "subgroup_diff":
        return [(1.0, h["a"], h["fraction"], h["strategy"]), (-1.0, h["b"], h["fraction"], h["strategy"])]
    if kind == "fraction_diff":
        return [(1.0, h["subgroup"], h["a"], h["strategy"]), (-1.0, h["subgroup"], h["b"], h["strategy"])]
    if kind == "strategy_diff":
        return [(1.0, h["subgroup"], h["fraction"], h["a"]), (-1.0, h["subgroup"], h["fraction"], h["b"])]
    if kind == "trend":  # least-squares slope of the gap on ln(fraction): a fixed linear combination of the gaps
        x = np.log(np.asarray(sorted(fractions), dtype=float))
        w = (x - x.mean()) / max(((x - x.mean()) ** 2).sum(), 1e-12)
        return [(float(wi), h["subgroup"], f, h["strategy"]) for wi, f in zip(w, sorted(fractions))]
    raise ValueError(f"unknown hypothesis kind {kind!r}")


def hypotheses(gaps: pd.DataFrame, boot: dict[tuple, np.ndarray], fractions: list[float], ci_level: float,
               which: str = "round1", rule: str = "round1") -> pd.DataFrame:
    """One row per hypothesis. `boot` must come from the bootstrap of the same `rule`.

    rule "round1": supported = expected sign, CI excludes 0, every seed has the same sign.
    rule "two_level": supported = expected sign and CI excludes 0 (the CI already includes seed variation).
    """
    rows = []
    for h in hypothesis_specs(fractions, which):
        es = h["eval_set"]
        values, boot_vals = None, None
        for w, sg, f, st in _terms(h, fractions):
            v, bv = _per_seed(gaps, es, sg, f, st), _boot(boot, es, sg, f, st)
            if w == -1.0:  # exact a - b, as in round 1
                values = values - v
                boot_vals = boot_vals - bv if boot_vals is not None and bv is not None else None
            elif values is None:
                values = v if w == 1.0 else w * v
                boot_vals = (bv if w == 1.0 else w * bv) if bv is not None else None
            else:
                values = values + w * v
                boot_vals = boot_vals + w * bv if boot_vals is not None and bv is not None else None
        values = values.dropna()
        lo, hi = _ci(boot_vals, ci_level)
        est = float(values.mean()) if len(values) else np.nan
        direction = {"> 0": est > 0, "< 0": est < 0, "!= 0": est != 0}[h["expected"]] if len(values) else None
        excludes_zero = bool(lo > 0 or hi < 0) if not np.isnan(lo) else None
        same_sign = bool((np.sign(values) == np.sign(est)).all() and est != 0) if len(values) else None
        needed = (direction, excludes_zero) if rule == "two_level" else (direction, excludes_zero, same_sign)
        supported = bool(all(needed)) if None not in needed else None
        row = {
            "id": h["id"], "description": h["description"], "expected": h["expected"], "n_seeds": len(values),
            "estimate": est, "sd_over_seeds": _sd(values), "per_seed": "; ".join(f"s{s}={v:+.4f}" for s, v in values.items()),
            "ci_low": lo, "ci_high": hi, "direction_as_expected": direction, "ci_excludes_zero": excludes_zero,
            "same_sign_all_seeds": same_sign, "supported": supported,
        }
        if "role" in h:
            row = {"role": h["role"], **row, "rule": rule}
        rows.append(row)
    return pd.DataFrame(rows)
