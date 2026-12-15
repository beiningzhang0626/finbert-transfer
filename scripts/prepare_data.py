"""Clean, deduplicate, label, and split the data.

  --stage candidates   exact dedup + near-duplicate candidates -> data/review/ (stop here for manual review)
  --stage finalize     apply decisions (or exact_only), FiQA labels, overlap removal, frozen splits -> data/processed/
"""

from __future__ import annotations

import argparse

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # make `finsent` importable without installing
from finsent.utils.io import configure_stdout  # noqa: E402

configure_stdout()

from finsent.config import load_yaml
from finsent.data.pipeline import REVIEW_FILE, SUMMARY_FILE, FrozenSplitsError, run_candidates, run_finalize


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["candidates", "finalize"], required=True)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--mode", choices=["exact_only", "review"], help="override dedup.near_dup_mode (finalize only)")
    ap.add_argument("--review-dir", help="override outputs.review_dir")
    ap.add_argument("--out-dir", help="override outputs.processed_dir (e.g. a scratch folder for a dry run)")
    ap.add_argument("--force", action="store_true", help="overwrite splits that were already frozen with different contents")
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    if args.stage == "candidates":
        s = run_candidates(cfg, args.review_dir)
        print(s["log"].to_string(index=False))
        print()
        for scope, c in s["per_scope"].items():
            print(f"{scope:14s} pairs={c['pairs']:4d}  numbers_differ={c['numbers_differ']:4d}  negation_differs={c['negation_differs']:4d}  decided={c['decided']}")
        print(f"\nReview file: {cfg['outputs']['review_dir'] if not args.review_dir else args.review_dir}/{REVIEW_FILE} "
              f"({s['n_pairs']} pairs, {s['n_decided']} decided). Instructions: {SUMMARY_FILE}")
        return

    try:
        s = run_finalize(cfg, args.mode, args.out_dir, args.review_dir, args.force)
    except FrozenSplitsError as e:
        raise SystemExit(f"ERROR: {e}")
    print(s["log"].to_string(index=False))
    m = s["manifest"]
    print(f"\nmode={s['mode']} data_version={s['data_version']} -> {s['out_dir']}")
    print(m.groupby(["source", "split"]).size().to_string())


if __name__ == "__main__":
    main()
