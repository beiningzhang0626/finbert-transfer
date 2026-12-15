"""Retrain a few round-1 runs on this machine and compare with the stored round-1 results.

  python scripts/parity_check.py            # trains into outputs/parity/, never into outputs/runs/

Four short runs: each model x strategy at 25% data, seed 42, with a learning rate from the middle of the
round-1 grid (head-only 3e-3, LoRA 5e-4). Mid-grid on purpose: at its selected rate of 3e-3, a round-1 LoRA
run retrained on other hardware collapsed to all-neutral, so runs near the top of the grid are not comparable
across machines. A new GPU does not reproduce the old numbers bit for bit; the check catches a broken
environment (tokenizer, vocabulary, checkpoint, library versions). It fails when validation macro-F1 differs
by more than --tolerance.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # make `finsent` importable without installing
from finsent.config import expand_grid, load_yaml, resolve_path  # noqa: E402
from finsent.training.dataset import load_data  # noqa: E402
from finsent.training.runner import execute, run_dir_for  # noqa: E402
from finsent.utils.io import read_csv, read_json  # noqa: E402


PARITY_LR = {"head_only": 3e-3, "lora": 5e-4}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--tolerance", type=float, default=0.03)
    ap.add_argument("--device", help="override training.device")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    runs = read_csv(resolve_path(cfg["output_dir"]) / "runs.csv", dtype={"run_id": str})
    rate = runs["strategy"].map(PARITY_LR)
    ref = runs[(runs["seed"] == 42) & (runs["fraction"] == 0.25) & ((runs["lr"] - rate).abs() < 1e-12)].set_index("run_id")["val_macro_f1"]
    here = copy.deepcopy(cfg)
    here["output_dir"] = "outputs/parity"
    here["local_model_dir"] = "models"  # used when scripts/fetch_models.py has been run; else the Hub
    specs = [s for s in expand_grid(cfg) if s.run_id in ref.index]
    manifest, data_version, subsets = load_data(here)
    print(execute(specs, here, manifest, data_version, force=True, device=args.device, subsets=subsets))
    worst = 0.0
    for s in specs:
        result = read_json(run_dir_for(here, s.run_id) / "result.json")
        if result.get("status") != "completed":
            raise SystemExit(f"PARITY FAILED: {s.run_id} did not complete: {result.get('error')}")
        diff = result["val_macro_f1"] - ref[s.run_id]
        worst = max(worst, abs(diff))
        print(f"{s.run_id:40s} round 1 {ref[s.run_id]:.4f}  here {result['val_macro_f1']:.4f}  diff {diff:+.4f}")
    if worst > args.tolerance:
        raise SystemExit(f"PARITY FAILED: largest difference {worst:.4f} > {args.tolerance}")
    print(f"parity OK (largest difference {worst:.4f}, tolerance {args.tolerance})")


if __name__ == "__main__":
    main()
