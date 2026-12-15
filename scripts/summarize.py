"""Metrics, paired gaps, hypotheses, tables, figures, and error samples from outputs/predictions.csv.

Also writes the exploratory polarity view (gold negative/positive only, larger of p(negative) and p(positive);
see finsent.analysis.gaps) as outputs/polarity_*.csv and reports/tables/polarity_table.*.

analysis.hypothesis_set and analysis.decision_rule in the config choose the tests and the rule ("round1" by
default; configs/round2.yaml uses "round2" and "two_level"). The other rule's verdicts on the main view and the
declared secondary analyses are written by scripts/secondary.py.

--seeds 42,43,44 restricts everything to those seeds (the first plan's seeds, kept as a robustness check; see
README) and writes to outputs/seeds_42_43_44/ and reports/seeds_42_43_44/ instead; error samples are not
repeated there.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # make `finsent` importable without installing
from finsent.utils.io import configure_stdout  # noqa: E402

configure_stdout()

from finsent.analysis.errors import write_error_samples
from finsent.analysis.figures import confusion_figure, learning_curves
from finsent.analysis.gaps import (POLARITY_LABELS, POLARITY_SUBGROUPS, bootstrap_gaps, compute_metrics, hypotheses,
                                   paired_gaps, polarity_view, summarize)
from finsent.analysis.tables import main_table, per_class_table, prediction_shares, to_markdown
from finsent.config import load_yaml, resolve_path
from finsent.training.dataset import load_manifest
from finsent.utils.io import read_csv, write_csv, write_text
from finsent.utils.run_id import fraction_tag


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--no-bootstrap", action="store_true")
    ap.add_argument("--seeds", help="comma-separated seed subset, e.g. 42,43,44 (writes to a seeds_* subfolder)")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    a = cfg["analysis"]
    src_dir, rep = resolve_path(cfg["output_dir"]), resolve_path(cfg["reports_dir"])
    out_dir = src_dir
    models = list(cfg["models"])
    pred = read_csv(src_dir / "predictions.csv", dtype={"sample_id": str})
    runs = read_csv(src_dir / "runs.csv")
    epochs_path = src_dir / "epoch_metrics.csv"
    epochs = read_csv(epochs_path) if epochs_path.exists() and epochs_path.stat().st_size > 5 else pd.DataFrame()
    manifest, _ = load_manifest(resolve_path(cfg["data"]["manifest"]))
    if args.seeds:
        keep = sorted({int(s) for s in args.seeds.split(",")})
        missing = sorted(set(keep) - set(pred["seed"].unique()))
        if missing:
            raise SystemExit(f"no predictions for seed(s) {missing}")
        pred, runs = pred[pred["seed"].isin(keep)], runs[runs["seed"].isin(keep)]
        if len(epochs):
            epochs = epochs[epochs["run_id"].isin(runs["run_id"])]
        tag = "seeds_" + "_".join(map(str, keep))
        out_dir, rep = src_dir / tag, rep / tag

    min_support = int(a.get("min_class_support", 10))
    metrics = compute_metrics(pred, min_support)
    gaps = paired_gaps(metrics, a["treatment"], a["baseline"])
    n_boot = 0 if args.no_bootstrap else int(a.get("bootstrap_resamples", 0))
    boot_seed = int(a.get("bootstrap_seed", 0))
    which, rule = a.get("hypothesis_set", "round1"), a.get("decision_rule", "round1")
    ci_note = "bootstrap CI over seeds and evaluation examples" if rule == "two_level" else "bootstrap CI over evaluation examples"
    boot = bootstrap_gaps(pred, a["treatment"], a["baseline"], n_boot, boot_seed, rule=rule)
    level = float(a.get("ci_level", 0.95))
    summary = summarize(gaps, boot, level)
    fractions = sorted({float(f) for f in pred["fraction"].unique()})
    hyp = hypotheses(gaps, boot, fractions, level, which, rule)

    # Exploratory polarity view: same pipeline on gold-non-neutral examples with a 2-class decision.
    pol = polarity_view(pred)
    pol_metrics = compute_metrics(pol, min_support, POLARITY_SUBGROUPS, POLARITY_LABELS)
    pol_gaps = paired_gaps(pol_metrics, a["treatment"], a["baseline"])
    pol_boot = bootstrap_gaps(pol, a["treatment"], a["baseline"], n_boot, boot_seed, POLARITY_SUBGROUPS, POLARITY_LABELS, rule)
    pol_summary = summarize(pol_gaps, pol_boot, level)
    pol_hyp = hypotheses(pol_gaps, pol_boot, fractions, level, which, rule)
    shares = prediction_shares(pred)

    write_csv(metrics, out_dir / "metrics.csv")
    write_csv(gaps, out_dir / "paired_gaps.csv")
    write_csv(summary, out_dir / "summary.csv")
    write_csv(hyp, out_dir / "hypotheses.csv")
    write_csv(pol_metrics, out_dir / "polarity_metrics.csv")
    write_csv(pol_summary, out_dir / "polarity_summary.csv")
    write_csv(pol_hyp, out_dir / "polarity_hypotheses.csv")

    md, tex = main_table(summary, a["baseline"], a["treatment"], markers=which == "round1", ci_note=ci_note)
    write_text(md, rep / "tables" / "main_table.md")
    write_text(tex, rep / "tables" / "main_table.tex")
    pol_md, pol_tex = main_table(pol_summary, a["baseline"], a["treatment"], markers=False, ci_note=ci_note, metric=(
        "Polarity view (exploratory): examples with gold negative or positive only; prediction = the larger of "
        "p(negative) and p(positive); 2-class macro-F1"))
    write_text(pol_md, rep / "tables" / "polarity_table.md")
    write_text(pol_tex, rep / "tables" / "polarity_table.tex")
    robustness = summary[summary["subgroup"].isin(["one_annotation", "multi_target_agree"])]
    selected = runs[runs["selected"].astype(str).str.lower() == "true"] if "selected" in runs.columns else runs.iloc[0:0]
    sel_path = src_dir / "selected.csv"
    if sel_path.exists() and not selected.empty:
        sel = read_csv(sel_path, dtype={"run_id": str})
        if "lr_grid_position" in sel.columns:
            selected = selected.merge(sel[["run_id", "lr_grid_position"]], on="run_id", how="left")
    params = selected[[c for c in ["model", "strategy", "fraction", "seed", "lr", "lr_grid_position", "best_epoch", "val_macro_f1",
                                   "trainable_params", "total_params", "n_train", "train_seconds", "train_truncated"]
                       if c in selected.columns]]
    stats_path = resolve_path(cfg["data"]["manifest"]).parent / "split_stats.csv"
    parts = [
        "# Appendix tables\n",
        "## Hypotheses\n", to_markdown(hyp),
        "## Accuracy and per-class F1 (mean over seeds)\n", to_markdown(per_class_table(metrics)),
        "## FiQA robustness subsets\n", to_markdown(robustness),
        "## Selected checkpoints: parameters and runtime\n", to_markdown(params),
        "## Predicted vs gold label shares (mean over seeds)\n", to_markdown(shares, ".3f"),
        "## Polarity view (exploratory)\n", pol_md,
        "### Hypothesis contrasts in the polarity view\n", to_markdown(pol_hyp),
    ]
    if stats_path.exists():
        parts += ["## Data counts\n", to_markdown(read_csv(stats_path))]
    write_text("\n".join(parts), rep / "tables" / "appendix_tables.md")

    for strategy in sorted(pred["strategy"].unique()):
        for fraction in fractions:
            confusion_figure(pred, models, strategy, fraction, rep / "figures" / f"confusion_{strategy}_{fraction_tag(fraction)}.png")
    learning_curves(epochs, runs, models, rep / "figures" / "learning_curves.png")
    paths = [] if args.seeds else write_error_samples(pred, manifest, models, a["error_source"], int(a["error_sample_size"]),
                                                      int(a["error_sample_seed"]), rep / "errors")

    print(md)
    print(hyp[["id", "expected", "n_seeds", "estimate", "ci_low", "ci_high"]].to_string(index=False))
    print("\npolarity view (exploratory):")
    print(pol_hyp[["id", "expected", "n_seeds", "estimate", "ci_low", "ci_high"]].to_string(index=False))
    print(f"\nwrote {out_dir}/metrics.csv, paired_gaps.csv, summary.csv, hypotheses.csv, polarity_*.csv; "
          f"{rep}/tables, figures, errors ({len(paths)} files)")


if __name__ == "__main__":
    main()
