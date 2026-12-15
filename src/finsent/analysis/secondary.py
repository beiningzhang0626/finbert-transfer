"""Declared secondary analyses on stored predictions (README, "Analysis plan"; NEXT_STEPS.md, part A).

Each classification view returns a copy of the prediction frame with `gold` or `pred` changed, so the main
pipeline (compute_metrics, paired_gaps, bootstrap, hypotheses) runs on it unchanged. Bootstrap CIs treat the
changed predictions as fixed: for the prior correction they do not include the uncertainty of the estimated
prior.

  prior_correction  A1  temperature-scale on PhraseBank validation, then swap the class prior (EM / oracle)
  spearman_*        A2  rank correlation of p(positive) - p(negative) with the FiQA score
  band_view         A3  FiQA gold labels under another neutral band
  allagree_view     A5  PhraseBank test sentences on which all annotators agreed
"""

from __future__ import annotations

import zipfile
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

from .. import LABELS
from ..data.fiqa_labels import score_to_label
from ..data.normalize import make_normalizer
from .gaps import CONDITION, _ci, _sd, subgroup_mask

P_COLS = [f"p_{label}" for label in LABELS]
LOGIT_COLS = [f"logit_{label}" for label in LABELS]
SPEARMAN_SUBGROUPS = [("fiqa", "primary"), ("fiqa", "primary_headline"), ("fiqa", "primary_post")]


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def log_scores(d: pd.DataFrame) -> np.ndarray:
    """Stored logits when present, else log of the stored probabilities (rounded to 6 decimals, floored at 1e-6)."""
    if all(c in d.columns for c in LOGIT_COLS) and d[LOGIT_COLS].notna().all().all():
        return d[LOGIT_COLS].to_numpy(dtype=float)
    return np.log(np.maximum(d[P_COLS].to_numpy(dtype=float), 1e-6))


def fit_temperature(z: np.ndarray, gold: np.ndarray) -> float:
    """T > 0 minimising the negative log-likelihood of softmax(z / T)."""
    def nll(t: float) -> float:
        p = _softmax(z / t)
        return float(-np.log(np.maximum(p[np.arange(len(gold)), gold], 1e-12)).mean())

    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def em_prior(p: np.ndarray, source: np.ndarray, tol: float = 1e-6, max_iter: int = 1000) -> np.ndarray:
    """Target class shares from unlabeled predictions (Saerens, Latinne & Decaestecker 2002)."""
    target = source.copy()
    for _ in range(max_iter):
        q = p * (target / source)
        q /= q.sum(axis=1, keepdims=True)
        new = q.mean(axis=0)
        done = np.abs(new - target).max() < tol
        target = new
        if done:
            break
    return target


def prior_correction(pred: pd.DataFrame, source_priors: dict[tuple[float, int], np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(EM-corrected frame, oracle-corrected frame, estimates). `source_priors`: (fraction, seed) -> train class shares.

    Per checkpoint: T from its pb_val rows; per eval set and text type: target prior by EM on all texts of that
    type (no labels), or the gold shares (oracle, an upper bound only). p'(y) ~ p(y) * target(y) / source(y).
    """
    label_id = {label: i for i, label in enumerate(LABELS)}
    em, oracle, est = [], [], []
    for run_id, d in pred.groupby("run_id", sort=True):
        first = d.iloc[0]
        source = source_priors[(float(first["fraction"]), int(first["seed"]))]
        val = d[d["eval_set"] == "pb_val"]
        if val.empty:
            raise ValueError(f"{run_id}: no pb_val predictions to calibrate on")
        t = fit_temperature(log_scores(val), val["gold"].map(label_id).to_numpy())
        for (eval_set, text_type), g in d[d["eval_set"] != "pb_val"].groupby(["eval_set", "text_type"], sort=True):
            p = _softmax(log_scores(g) / t)
            gold_share = np.array([(g["gold"] == label).mean() for label in LABELS])
            targets = {"em": em_prior(p, source), "oracle": gold_share}
            for name, sink in (("em", em), ("oracle", oracle)):
                q = p * (targets[name] / source)
                q /= q.sum(axis=1, keepdims=True)
                c = g.copy()
                c[P_COLS] = q
                c["pred"] = [LABELS[i] for i in q.argmax(axis=1)]
                sink.append(c)
            est.append({"run_id": run_id, **{k: first[k] for k in ("model", "fraction", "strategy", "seed")},
                        "eval_set": eval_set, "text_type": text_type, "n": len(g), "temperature": t,
                        **{f"source_{label}": source[i] for i, label in enumerate(LABELS)},
                        **{f"em_{label}": targets["em"][i] for i, label in enumerate(LABELS)},
                        **{f"gold_{label}": gold_share[i] for i, label in enumerate(LABELS)}})
    return pd.concat(em, ignore_index=True), pd.concat(oracle, ignore_index=True), pd.DataFrame(est)


def band_view(pred: pd.DataFrame, manifest: pd.DataFrame, band: float) -> pd.DataFrame:
    """FiQA gold relabelled with `band` from the per-annotation scores; texts whose annotations then disagree are dropped."""
    scores = manifest.loc[manifest["source"] == "fiqa"].set_index("sample_id")["scores"].astype(str)
    relabel = {}
    for sample_id, raw in scores.items():
        labels = {score_to_label(float(x), band) for x in raw.split(";")}
        relabel[sample_id] = labels.pop() if len(labels) == 1 else None
    d = pred[pred["eval_set"] != "pb_val"].copy()
    fiqa = d["eval_set"] == "fiqa"
    d.loc[fiqa, "gold"] = d.loc[fiqa, "sample_id"].map(relabel)
    return d[d["gold"].notna()].reset_index(drop=True)


def allagree_ids(manifest: pd.DataFrame, data_cfg: dict[str, Any], zip_path) -> set[str]:
    """PhraseBank sample IDs whose normalized text is in Sentences_AllAgree.txt."""
    member = data_cfg["phrasebank"]["member"].replace("50Agree", "AllAgree")
    with zipfile.ZipFile(zip_path) as zf:
        lines = zf.read(member).decode(data_cfg["phrasebank"].get("encoding", "latin-1")).splitlines()
    norm = make_normalizer(data_cfg.get("normalization", {}))
    agreed = {norm(line.rsplit("@", 1)[0].strip()) for line in lines if "@" in line}
    pb = manifest[manifest["source"] == "phrasebank"]
    return set(pb.loc[pb["text"].map(norm).isin(agreed), "sample_id"])


def allagree_view(pred: pd.DataFrame, ids: set[str]) -> pd.DataFrame:
    return pred[(pred["eval_set"] == "pb_test") & pred["sample_id"].isin(ids)].reset_index(drop=True)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = rankdata(a), rankdata(b)
    sa, sb = ra.std(), rb.std()
    return float(((ra - ra.mean()) * (rb - rb.mean())).mean() / (sa * sb)) if sa > 0 and sb > 0 else 0.0


SPEARMAN_SCORE = ("gold_score", "model_score", spearman)


def spearman_frame(pred: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """FiQA rows with `gold_score` (mean annotation score) and `model_score` = p(positive) - p(negative)."""
    d = pred[pred["eval_set"] == "fiqa"].copy()
    d["gold_score"] = d["sample_id"].map(manifest.set_index("sample_id")["mean_score"]).astype(float)
    d["model_score"] = d["p_positive"].astype(float) - d["p_negative"].astype(float)
    return d.reset_index(drop=True)


def spearman_gaps(frame: pd.DataFrame, treatment: str, baseline: str) -> pd.DataFrame:
    """Seed-paired gap rho(treatment) - rho(baseline) per condition and FiQA subgroup."""
    rows = []
    for (model, fraction, strategy, seed), d in frame.groupby(["model", "fraction", "strategy", "seed"], sort=True):
        for eval_set, subgroup in SPEARMAN_SUBGROUPS:
            sub = d[subgroup_mask(d, subgroup)]
            rows.append({"model": model, "fraction": fraction, "strategy": strategy, "seed": seed, "eval_set": eval_set,
                         "subgroup": subgroup, "n": len(sub), "rho": spearman(sub["gold_score"].to_numpy(), sub["model_score"].to_numpy())})
    m = pd.DataFrame(rows)
    keys = CONDITION + ["eval_set", "subgroup"]
    joined = m[m["model"] == baseline].merge(m[m["model"] == treatment], on=keys + ["n"], suffixes=("_baseline", "_treatment"))
    joined["gap"] = joined["rho_treatment"] - joined["rho_baseline"]
    return joined.drop(columns=["model_baseline", "model_treatment"])


def spearman_summary(gaps: pd.DataFrame, boot: dict[tuple, np.ndarray], ci_level: float) -> pd.DataFrame:
    rows = []
    for (eval_set, subgroup, fraction, strategy), g in gaps.groupby(["eval_set", "subgroup", "fraction", "strategy"], sort=False):
        lo, hi = _ci(boot.get((eval_set, subgroup, fraction, strategy)), ci_level)
        rows.append({"eval_set": eval_set, "subgroup": subgroup, "fraction": fraction, "strategy": strategy,
                     "n_samples": int(g["n"].iloc[0]), "n_seeds": len(g), "baseline_rho_mean": g["rho_baseline"].mean(),
                     "treatment_rho_mean": g["rho_treatment"].mean(), "gap_mean": g["gap"].mean(), "gap_sd": _sd(g["gap"]),
                     "gap_ci_low": lo, "gap_ci_high": hi})
    return pd.DataFrame(rows)
