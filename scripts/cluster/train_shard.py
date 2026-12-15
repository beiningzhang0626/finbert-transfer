"""Train one slice of a grid without aggregating (for several processes running side by side).

  python scripts/cluster/train_shard.py --config configs/round2.yaml --only strategy=lora --only model=bert \
      --only fraction=0.25 --only seed=42 --device cuda

Finished runs are skipped. Afterwards run `scripts/run_experiments.py` once (all runs complete -> it only
aggregates and selects); concurrent aggregation from several processes is what this script avoids.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from finsent.config import expand_grid, load_yaml  # noqa: E402
from finsent.training.dataset import load_data  # noqa: E402
from finsent.training.runner import execute  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", action="append", default=[], help="key=value[,value]; keys model/fraction/strategy/seed/lr")
    ap.add_argument("--device")
    ap.add_argument("--force", action="store_true", help="retrain finished or stale runs in the slice")
    args = ap.parse_args()
    only = dict(item.split("=", 1) for item in args.only)
    cfg = load_yaml(args.config)
    todo = expand_grid(cfg, only)
    manifest, data_version, subsets = load_data(cfg)
    counts = execute(todo, cfg, manifest, data_version, force=args.force, device=args.device, subsets=subsets)
    print(counts)
    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
