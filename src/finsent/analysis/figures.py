"""Static report figures: confusion matrices and validation learning curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .. import LABEL2ID, LABELS  # noqa: E402
from ..evaluation.metrics import confusion  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from ..utils.run_id import format_lr, fraction_tag  # noqa: E402
from .gaps import subgroup_mask  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SERIES = ["#2a78d6", "#eb6834"]  # categorical slots 1-2, assigned in model order
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK_SECONDARY, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": False, "font.size": 9,
})


def _seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)


def confusion_figure(pred: pd.DataFrame, models: list[str], strategy: str, fraction: float, out_path: Path) -> None:
    """Row-normalised confusion matrices summed over seeds: rows = eval set, columns = model."""
    panels = [("pb_test", "all", "PhraseBank test"), ("fiqa", "primary", "FiQA primary")]
    cond = pred[(pred["strategy"] == strategy) & np.isclose(pred["fraction"], fraction)]
    if cond.empty:
        return
    fig, axes = plt.subplots(len(panels), len(models), figsize=(3.2 * len(models), 3.0 * len(panels)), squeeze=False)
    cmap = _seq_cmap()
    for r, (eval_set, subgroup, title) in enumerate(panels):
        for c, model in enumerate(models):
            ax = axes[r][c]
            d = cond[(cond["eval_set"] == eval_set) & (cond["model"] == model)]
            d = d[subgroup_mask(d, subgroup)] if len(d) else d
            cm = confusion(d["gold"].map(LABEL2ID).to_numpy(), d["pred"].map(LABEL2ID).to_numpy()) if len(d) else np.zeros((3, 3), int)
            rates = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            ax.imshow(rates, cmap=cmap, vmin=0, vmax=1)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{cm[i, j]}\n{rates[i, j]:.0%}", ha="center", va="center", fontsize=8,
                            color="#ffffff" if rates[i, j] > 0.55 else INK)
            ax.set_xticks(range(3), [l[:3] for l in LABELS])
            ax.set_yticks(range(3), [l[:3] for l in LABELS])
            ax.set_xlabel("predicted")
            if c == 0:
                ax.set_ylabel(f"{title}\ngold")
            if r == 0:
                ax.set_title(model, color=INK)
    fig.suptitle(f"{strategy}, {round(fraction * 100)}% train data (counts summed over seeds; colour = row share)", fontsize=9, color=INK_SECONDARY)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def learning_curves(epochs: pd.DataFrame, runs: pd.DataFrame, models: list[str], out_path: Path) -> None:
    """Validation macro-F1 per epoch; one panel per (strategy, fraction); colour = model, line style = learning rate.

    Line styles rank the learning rates within a panel (lr 1 = smallest); each panel title lists its values.
    """
    if epochs.empty:
        return
    meta = runs[["run_id", "model", "fraction", "strategy", "seed", "lr"]]
    d = epochs.merge(meta, on="run_id", how="inner")
    conds = sorted({(s, f) for s, f in zip(d["strategy"], d["fraction"])}, key=lambda x: (x[0], -x[1]))
    fig, axes = plt.subplots(1, len(conds), figsize=(3.8 * len(conds), 3.4), squeeze=False, sharey=True)
    styles = ["-", "--", ":", "-."]
    legend_ax, max_lrs = axes[0][0], 0
    for ax, (strategy, fraction) in zip(axes[0], conds):
        part = d[(d["strategy"] == strategy) & np.isclose(d["fraction"], fraction)]
        lrs = sorted(part["lr"].unique())
        if len(lrs) > max_lrs:
            legend_ax, max_lrs = ax, len(lrs)
        for mi, model in enumerate(models):
            for li, lr in enumerate(lrs):
                g = part[(part["model"] == model) & np.isclose(part["lr"], lr)].groupby("epoch")["val_macro_f1"].mean()
                if g.empty:
                    continue
                ax.plot(g.index, g.values, color=SERIES[mi % len(SERIES)], linestyle=styles[li % len(styles)], linewidth=1.8,
                        marker="o", markersize=3.5, label=f"{model}, lr {li + 1}")
        span = "lr 1" if len(lrs) == 1 else f"lr 1-{len(lrs)}"
        ax.set_title(f"{strategy}, {fraction_tag(fraction)}\n{span}: " + ", ".join(format_lr(x) for x in lrs), color=INK)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("validation macro-F1 (mean over seeds)")
    handles, labels = legend_ax.get_legend_handles_labels()
    ncol = max(1, max_lrs)
    if len(handles) == len(models) * ncol:  # legends fill column by column: interleave so that each row is one model
        order = [mi * ncol + li for li in range(ncol) for mi in range(len(models))]
        handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    rows = -(-len(labels) // ncol) if labels else 1
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False, fontsize=8, handlelength=3.5)
    fig.tight_layout(rect=(0, 0.06 + 0.06 * rows, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
