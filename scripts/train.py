"""Train a single run of the grid, e.g.

  python scripts/train.py --run-id finbert_f025_lora_lr2e-04_s42
"""

from __future__ import annotations

import argparse

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # make `finsent` importable without installing
from finsent.utils.io import configure_stdout  # noqa: E402

configure_stdout()

from finsent.config import expand_grid, load_yaml
from finsent.training.dataset import load_data
from finsent.training.runner import execute


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--force", action="store_true", help="retrain even if finished")
    ap.add_argument("--device", help="override training.device")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    specs = [s for s in expand_grid(cfg) if s.run_id == args.run_id]
    if not specs:
        raise SystemExit(f"{args.run_id} is not in the grid of {args.config}; see `run_experiments.py --dry-run`")
    manifest, data_version, subsets = load_data(cfg)
    print(execute(specs, cfg, manifest, data_version, force=args.force, device=args.device, subsets=subsets))


if __name__ == "__main__":
    main()
