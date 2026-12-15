"""Figures for the report draft (paper/figures/), from the round-2 outputs.

  python scripts/report_figures.py

fig_gap_fraction.pdf  FinBERT - BERT macro-F1 gap against training-set size, per strategy (H1, H3, H4)
fig_neutral.pdf       predicted neutral share on FiQA vs gold (a) and the H2 contrast under every view (b)
Colors: models blue/orange, strategies green/violet/red (both validated for colour-vision deficiency, all pairs).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "outputs" / "round2"
OUT = ROOT / "paper" / "figures"

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL = {"bert": "#257de0", "finbert": "#f47230"}
STRAT = {"head_only": ("Linear head", "#008a17", "o"), "head_only_mlp": ("MLP head", "#6a4ce2", "s"), "lora": ("LoRA", "#ec4647", "^")}
N_TRAIN = {0.05: 192, 0.1: 384, 0.25: 961, 0.5: 1923, 1.0: 3843}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.titlesize": 9, "axes.titleweight": "bold",
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    preview = __import__("os").environ.get("PREVIEW_DIR")  # optional PNG copies for checking the layout
    if preview:
        fig.savefig(Path(preview) / f"{name}.png", dpi=200)


def gap_fraction() -> None:
    s = pd.read_csv(R2 / "summary.csv")
    panels = [("pb_test", "all", "PhraseBank test"), ("fiqa", "primary", "FiQA primary")]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.3), sharey=True)
    strategies = [k for k in STRAT if k in set(s["strategy"])]
    dodge = {k: (i - (len(strategies) - 1) / 2) * 0.045 for i, k in enumerate(strategies)}
    for ax, (ev, sub, title) in zip(axes, panels):
        ax.axhline(0, color=TEXT2, lw=0.8, zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        for k in strategies:
            name, color, marker = STRAT[k]
            d = s[(s.eval_set == ev) & (s.subgroup == sub) & (s.strategy == k)].sort_values("fraction")
            x = np.array([N_TRAIN[f] for f in d.fraction]) * 10 ** dodge[k]
            ax.errorbar(x, d.gap_mean, yerr=[d.gap_mean - d.gap_ci_low, d.gap_ci_high - d.gap_mean], color=color, lw=1.4,
                        marker=marker, ms=4.5, mec="white", mew=0.6, elinewidth=0.9, capsize=0, label=name, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks(list(N_TRAIN.values()), [f"{v:,}" for v in N_TRAIN.values()])
        ax.minorticks_off()
        ax.set_xlabel("PhraseBank training sentences")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Macro-F1 gap (FinBERT $-$ BERT)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=len(l), handlelength=1.8, fontsize=8)
    save(fig, "fig_gap_fraction")
    plt.close(fig)


def neutral() -> None:
    p = pd.read_csv(R2 / "predictions.csv", usecols=["model", "fraction", "strategy", "seed", "eval_set", "text_type", "is_primary", "gold", "pred"])
    f = p[(p.eval_set == "fiqa") & p.is_primary & (p.fraction == 1.0) & (p.strategy == "head_only")]
    share = f.assign(neu=f.pred.eq("neutral")).groupby(["text_type", "model", "seed"]).neu.mean().groupby(["text_type", "model"]).agg(["mean", "std"])
    gold = f[(f.model == "bert") & (f.seed == f.seed.min())].assign(neu=lambda d: d.gold.eq("neutral")).groupby("text_type").neu.mean()

    views = [("3-class (main)", "hypotheses.csv", True), ("Band 0.05", "secondary/band005_hypotheses.csv", True),
             ("Band 0.20", "secondary/band020_hypotheses.csv", True), ("Polarity", "polarity_hypotheses.csv", True),
             ("Spearman $\\rho$", "secondary/spearman_hypotheses.csv", True),
             ("Prior, gold shares", "secondary/prior_oracle_hypotheses.csv", True),
             ("Prior, EM shares$^\\dagger$", "secondary/prior_em_hypotheses.csv", False)]
    rows = []
    for name, file, ok in views:
        h = pd.read_csv(R2 / file)
        h = h[h.id == "H2"].iloc[0]
        rows.append((name, h.estimate, h.ci_low, h.ci_high, ok))

    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.45), gridspec_kw={"width_ratios": [1, 1.0], "wspace": 0.95})
    types = [("headline", "Headlines"), ("post", "Posts")]
    w = 0.26
    for i, (t, label) in enumerate(types):
        a.bar(i - w, gold[t], w * 0.92, color="#b3b3b3", zorder=2, label="Gold" if i == 0 else None)
        for j, m in enumerate(["bert", "finbert"]):
            mu, sd = share.loc[(t, m), "mean"], share.loc[(t, m), "std"]
            a.bar(i + j * w, mu, w * 0.92, color=MODEL[m], zorder=2, label={"bert": "BERT", "finbert": "FinBERT"}[m] if i == 0 else None)
            a.errorbar(i + j * w, mu, yerr=sd, color=TEXT, lw=0.8, capsize=0, zorder=3)
        tops = [(gold[t], 0.0)] + [(share.loc[(t, m), "mean"], share.loc[(t, m), "std"]) for m in ["bert", "finbert"]]
        for k, (v, sd) in enumerate(tops):
            a.text(i + (k - 1) * w, v + sd + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=6.8, color=TEXT,
                   bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"), zorder=4)
    a.axhline(0.593, color=TEXT2, lw=0.8, ls=(0, (3, 2)), zorder=1, label="PhraseBank train (59%)")
    a.set_xticks([0, 1], [l for _, l in types])
    a.set_ylim(0, 1.12)
    a.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    a.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    a.set_ylabel("Texts labelled neutral")
    a.set_title("(a) Neutral share, FiQA primary", loc="left")
    a.legend(loc="upper left", fontsize=7.0, handlelength=1.4, ncol=2, columnspacing=0.8, bbox_to_anchor=(0, 1.03))

    y = np.arange(len(rows))[::-1]
    b.axvspan(-0.3, 0, color="#f2f2f2", zorder=0)
    b.text(-0.005, len(rows) - 0.35, "H2 direction", ha="right", va="center", fontsize=6.8, color=TEXT2)
    b.axvline(0, color=TEXT2, lw=0.8, zorder=1)
    for yi, (name, est, lo, hi, ok) in zip(y, rows):
        b.plot([lo, hi], [yi, yi], color=TEXT, lw=1.1, zorder=2)
        b.plot(est, yi, "o", ms=4.5, mfc=TEXT if ok else "white", mec=TEXT, mew=1.0, zorder=3)
    b.set_yticks(y, [r[0] for r in rows])
    b.tick_params(axis="y", length=0)
    lo_all, hi_all = min(r[2] for r in rows), max(r[3] for r in rows)
    b.set_xlim(min(lo_all, -0.05) - 0.02, hi_all + 0.02)
    b.set_ylim(-0.6, len(rows) - 0.1)
    b.set_xticks([-0.1, 0.0, 0.1, 0.2])
    b.set_xlabel("Gap(posts) $-$ gap(headlines)")
    b.set_title("(b) H2 contrast by view", loc="left")
    save(fig, "fig_neutral")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    gap_fraction()
    neutral()
    print("wrote", *sorted(x.name for x in OUT.glob("*.pdf")))
    sys.exit(0)
