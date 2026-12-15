"""Main comparison table and appendix tables (Markdown + LaTeX)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import LABELS
from .gaps import subgroup_mask

MAIN_COLUMNS = [
    ("pb_test", "all", "PhraseBank test"),
    ("fiqa", "primary", "FiQA primary"),
    ("fiqa", "primary_headline", "FiQA headlines"),
    ("fiqa", "primary_post", "FiQA posts"),
]
STRATEGY_NAMES = {"head_only": "Head-only", "head_only_mlp": "Head-only (MLP)", "lora": "LoRA"}


def _markers(strategy: str, fraction: float, eval_set: str, subgroup: str, small: float | None) -> str:
    tags = []
    if strategy == "head_only" and np.isclose(fraction, 1.0):
        if eval_set == "pb_test":
            tags.append("H1")
        if subgroup in ("primary_headline", "primary_post"):
            tags.append("H2")
    if strategy == "head_only" and small is not None and (eval_set, subgroup) in (("pb_test", "all"), ("fiqa", "primary")):
        tags.append("H3")
    if eval_set == "fiqa" and subgroup == "primary":
        tags.append("H4")
    return ",".join(tags)


def _cell(r: pd.Series, with_sd: bool) -> tuple[str, str, str]:
    def fmt(mean, sd, signed=False):
        s = f"{mean:+.3f}" if signed else f"{mean:.3f}"
        return s + (f" ± {sd:.3f}" if with_sd and not np.isnan(sd) else "")

    gap = fmt(r["gap_mean"], r["gap_sd"], signed=True)
    if not np.isnan(r["gap_ci_low"]):
        gap += f" [{r['gap_ci_low']:+.3f}, {r['gap_ci_high']:+.3f}]"
    return fmt(r["baseline_f1_mean"], r["baseline_f1_sd"]), fmt(r["treatment_f1_mean"], r["treatment_f1_sd"]), gap


def main_table(summary: pd.DataFrame, baseline: str, treatment: str, metric: str = "Macro-F1",
               markers: bool = True, ci_note: str = "bootstrap CI over evaluation examples") -> tuple[str, str]:
    """Rows: strategy x fraction. Column groups: eval set / subgroup, each baseline, treatment, gap.

    `metric` opens the table note; `markers` tags the cells each hypothesis is tested on (round-1 set).
    """
    fractions = sorted(summary["fraction"].unique(), reverse=True)
    small = min(fractions) if min(fractions) < 1.0 else None
    with_sd = bool((summary["n_seeds"] > 1).any())
    header = ["Strategy", "Data"]
    for _, _, name in MAIN_COLUMNS:
        header += [f"{name}: {baseline}", f"{treatment}", "Δ (CI)"]
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    tex_rows = []
    present = list(summary["strategy"].unique())
    for strategy in [s for s in STRATEGY_NAMES if s in present] + sorted(s for s in present if s not in STRATEGY_NAMES):
        for fraction in fractions:
            cells_md, cells_tex = [STRATEGY_NAMES.get(strategy, strategy), f"{round(fraction * 100)}%"], [STRATEGY_NAMES.get(strategy, strategy), f"{round(fraction * 100)}\\%"]
            for eval_set, subgroup, _ in MAIN_COLUMNS:
                hit = summary[(summary["eval_set"] == eval_set) & (summary["subgroup"] == subgroup)
                              & (summary["strategy"] == strategy) & np.isclose(summary["fraction"], fraction)]
                if hit.empty:
                    cells_md += ["–"] * 3
                    cells_tex += ["--"] * 3
                    continue
                b, t, g = _cell(hit.iloc[0], with_sd)
                mark = _markers(strategy, fraction, eval_set, subgroup, small) if markers else ""
                g_md = g + (f" **{mark}**" if mark else "")
                cells_md += [b, t, g_md]
                cells_tex += [b.replace("±", "$\\pm$"), t.replace("±", "$\\pm$"), g.replace("±", "$\\pm$") + (f"$^{{{mark}}}$" if mark else "")]
            md.append("| " + " | ".join(cells_md) + " |")
            tex_rows.append(" & ".join(cells_tex) + r" \\")
    note = (f"{metric}. Δ = {treatment} − {baseline}, paired within seed, averaged over seeds"
            + (" (± SD over seeds)" if with_sd else "") + f"; brackets: {ci_note}."
            + (" Bold tags mark the cells each hypothesis is tested on." if markers else ""))
    md_text = "\n".join(md) + "\n\n" + note + "\n"
    col_spec = "ll" + "rrr" * len(MAIN_COLUMNS)
    group_header = " & ".join(["", ""] + [f"\\multicolumn{{3}}{{c}}{{{name}}}" for _, _, name in MAIN_COLUMNS]) + r" \\"
    sub_header = " & ".join(["Strategy", "Data"] + [baseline, treatment, "$\\Delta$"] * len(MAIN_COLUMNS)) + r" \\"
    tex = "\n".join([
        r"\begin{tabular}{" + col_spec + "}", r"\toprule", group_header, sub_header, r"\midrule", *tex_rows, r"\bottomrule", r"\end{tabular}",
    ]) + "\n"
    return md_text, tex


def to_markdown(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def per_class_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Seed-averaged accuracy and per-class F1 per model, condition, and subgroup."""
    keys = ["eval_set", "subgroup", "strategy", "fraction", "model"]
    cols = ["n", "macro_f1", "accuracy", "f1_negative", "f1_neutral", "f1_positive", "support_negative", "support_neutral", "support_positive"]
    out = metrics.groupby(keys, sort=False)[cols].mean().reset_index()
    out["low_class_support"] = metrics.groupby(keys, sort=False)["low_class_support"].any().to_numpy()
    out["n_seeds"] = metrics.groupby(keys, sort=False)["seed"].nunique().to_numpy()
    return out


def prediction_shares(pred: pd.DataFrame) -> pd.DataFrame:
    """Share of each predicted label next to the gold shares, per model, condition, and main-table column.

    Shares are computed per run and averaged over seeds. A large excess of predicted neutral on FiQA is the
    label-prior shift that the polarity view removes.
    """
    rows = []
    for (model, strategy, fraction, seed), d in pred.groupby(["model", "strategy", "fraction", "seed"], sort=True):
        for eval_set, subgroup, name in MAIN_COLUMNS:
            e = d[d["eval_set"] == eval_set]
            sub = e[subgroup_mask(e, subgroup)] if len(e) else e
            if sub.empty:
                continue
            row = {"eval_set": name, "strategy": strategy, "fraction": fraction, "model": model, "seed": seed, "n": len(sub)}
            for label in LABELS:
                row[f"gold_{label}"] = float((sub["gold"] == label).mean())
            for label in LABELS:
                row[f"pred_{label}"] = float((sub["pred"] == label).mean())
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    keys = ["eval_set", "strategy", "fraction", "model"]
    out = df.groupby(keys, sort=False).agg(n=("n", "first"), n_seeds=("seed", "nunique"),
                                           **{c: (c, "mean") for c in df.columns if c.startswith(("gold_", "pred_"))})
    order = {name: i for i, (_, _, name) in enumerate(MAIN_COLUMNS)}
    out = out.reset_index().sort_values(["eval_set", "strategy", "fraction", "model"], key=lambda c: c.map(order) if c.name == "eval_set"
                                        else (-c if c.name == "fraction" else c))
    return out.reset_index(drop=True)
