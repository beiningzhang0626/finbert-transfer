"""Declared secondary analyses on outputs/predictions.csv -> outputs/secondary/, reports/tables/secondary_tables.md.

  python scripts/secondary.py                               # round 1
  python scripts/secondary.py --config configs/round2.yaml  # round 2

Views (finsent.analysis.secondary; README "Analysis plan"; NEXT_STEPS.md part A):
  other_rule    A7  the main view under the decision rule that is NOT the config's primary one
  prior_em      A1  prior correction, target prior estimated by EM from unlabeled texts
  prior_oracle  A1  prior correction with the gold class shares (upper bound only, uses FiQA labels)
  band005/020   A3  FiQA gold under neutral bands 0.05 and 0.20 (0.10 is the main analysis)
  allagree      A5  PhraseBank test sentences on which all annotators agreed
  spearman      A2  Spearman correlation of p(positive) - p(negative) with the FiQA score
Nothing here changes a primary verdict; no existing output file is rewritten.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # make `finsent` importable without installing
from finsent.utils.io import configure_stdout  # noqa: E402

configure_stdout()

from finsent import LABELS  # noqa: E402
from finsent.analysis import secondary as sec  # noqa: E402
from finsent.analysis.gaps import (SUBGROUPS, bootstrap_gaps, bootstrap_seed_gaps, compute_metrics, example_level,  # noqa: E402
                                   hypotheses, paired_gaps, summarize, two_level)
from finsent.analysis.tables import main_table, to_markdown  # noqa: E402
from finsent.config import load_yaml, resolve_path  # noqa: E402
from finsent.training.dataset import load_data, select_train  # noqa: E402
from finsent.utils.io import read_csv, write_csv, write_text  # noqa: E402

TITLES = {
    "prior_em": "A1. Prior correction, EM estimate of the target class shares (no FiQA labels used)",
    "prior_oracle": "A1. Prior correction with the gold class shares (upper bound only; uses FiQA labels)",
    "band005": "A3. Neutral band 0.05 (FiQA gold relabelled)",
    "band020": "A3. Neutral band 0.20 (FiQA gold relabelled)",
    "allagree": "A5. PhraseBank test, sentences on which all annotators agreed",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--data-config", default="configs/data.yaml")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    a = cfg["analysis"]
    t, b, level = a["treatment"], a["baseline"], float(a.get("ci_level", 0.95))
    n_boot, boot_seed, min_support = int(a.get("bootstrap_resamples", 0)), int(a.get("bootstrap_seed", 0)), int(a.get("min_class_support", 10))
    which, rule = a.get("hypothesis_set", "round1"), a.get("decision_rule", "round1")
    ci_note = "bootstrap CI over seeds and evaluation examples" if rule == "two_level" else "bootstrap CI over evaluation examples"
    src = resolve_path(cfg["output_dir"])
    out, rep = src / "secondary", resolve_path(cfg["reports_dir"]) / "tables"
    pred = read_csv(src / "predictions.csv", dtype={"sample_id": str})
    manifest, _, subsets = load_data(cfg)
    fractions = sorted({float(f) for f in pred["fraction"].unique()})
    main_pred = pred[pred["eval_set"] != "pb_val"]
    parts = ["# Secondary analyses\n", f"Declared in README, \"Analysis plan\". Tests: {which}; decision rule: {rule}; brackets: {ci_note}.\n"]

    def tested(hyp):
        return hyp[hyp["n_seeds"] > 0].reset_index(drop=True)

    # A7: the main view under the other decision rule
    other = "round1" if rule == "two_level" else "two_level"
    gaps = paired_gaps(compute_metrics(main_pred, min_support), t, b)
    hyp = tested(hypotheses(gaps, bootstrap_gaps(main_pred, t, b, n_boot, boot_seed, rule=other), fractions, level, which, other))
    write_csv(hyp, out / f"main_hypotheses_{other}.csv")
    parts += [f"## A7. Main view under the other decision rule ({other})\n",
              "round1: CI over evaluation examples, and every seed must have the same sign. "
              "two_level: CI over seeds and evaluation examples.\n", to_markdown(hyp)]

    # A1, A3, A5: classification views through the main pipeline
    priors = {}
    for fraction, seed in {(float(f), int(s)) for f, s in zip(pred["fraction"], pred["seed"])}:
        counts = select_train(manifest, fraction, seed, subsets)["label"].value_counts()
        priors[(fraction, seed)] = np.array([counts.get(label, 0) for label in LABELS], dtype=float) / counts.sum()
    em, oracle, estimates = sec.prior_correction(pred, priors)
    write_csv(estimates, out / "prior_estimates.csv")
    views = {"prior_em": em, "prior_oracle": oracle, "band005": sec.band_view(pred, manifest, 0.05), "band020": sec.band_view(pred, manifest, 0.20)}
    zip_path = resolve_path(load_yaml(args.data_config)["phrasebank"]["zip_path"])
    if zip_path.exists():
        views["allagree"] = sec.allagree_view(pred, sec.allagree_ids(manifest, load_yaml(args.data_config), zip_path))
    else:
        print(f"note: {zip_path} is missing, the AllAgree view (A5) is skipped")
    for name, frame in views.items():
        subgroups = [("pb_test", "all")] if name == "allagree" else SUBGROUPS
        gaps = paired_gaps(compute_metrics(frame, min_support, subgroups), t, b)
        boot = bootstrap_gaps(frame, t, b, n_boot, boot_seed, subgroups, rule=rule)
        summary = summarize(gaps, boot, level)
        hyp = tested(hypotheses(gaps, boot, fractions, level, which, rule))
        write_csv(summary, out / f"{name}_summary.csv")
        write_csv(hyp, out / f"{name}_hypotheses.csv")
        parts += [f"## {TITLES[name]}\n", main_table(summary, b, t, markers=False, ci_note=ci_note)[0], to_markdown(hyp)]
        if name == "prior_oracle":
            est = estimates.groupby(["eval_set", "text_type", "strategy", "fraction", "model"], sort=True)[
                ["temperature", *[c for c in estimates.columns if c.startswith(("source_", "em_", "gold_"))]]].mean().reset_index()
            parts += ["### Class shares: training set, EM estimate, gold (mean over seeds)\n", to_markdown(est, ".3f")]

    # A2: Spearman correlation (not a classification metric, so its own gap and summary tables)
    frame = sec.spearman_frame(pred, manifest)
    gaps = sec.spearman_gaps(frame, t, b)
    per_seed = bootstrap_seed_gaps(frame, t, b, n_boot, boot_seed, sec.SPEARMAN_SUBGROUPS, score=sec.SPEARMAN_SCORE)
    boot = two_level(per_seed, boot_seed) if rule == "two_level" else example_level(per_seed)
    summary = sec.spearman_summary(gaps, boot, level)
    hyp = tested(hypotheses(gaps, boot, fractions, level, which, rule))
    write_csv(summary, out / "spearman_summary.csv")
    write_csv(hyp, out / "spearman_hypotheses.csv")
    parts += ["## A2. Spearman correlation of p(positive) - p(negative) with the FiQA score\n",
              "Gap = rho(treatment) - rho(baseline), paired within seed. No neutral band and no class shares are involved.\n",
              to_markdown(summary), to_markdown(hyp)]

    write_text("\n".join(parts), rep / "secondary_tables.md")
    print(f"wrote {out}/*.csv and {rep / 'secondary_tables.md'}")


if __name__ == "__main__":
    main()
