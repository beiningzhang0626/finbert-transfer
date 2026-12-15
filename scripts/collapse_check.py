"""Do round-1 LoRA runs at lr 3e-3 collapse to all-neutral on this machine? (README, "Round-2 addendum")

  python scripts/collapse_check.py      # retrains into outputs/parity/collapse/, never into outputs/runs/

Retrains every round-1 LoRA run at 3e-3 (both models, 25% and 100%, seeds 42-46) with the round-1 config and
prints its best and per-epoch validation macro-F1 next to round 1. Predicting neutral for everything gives 0.248.
Diagnostic only; nothing here enters a result.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finsent.config import expand_grid, load_yaml, resolve_path  # noqa: E402
from finsent.training.dataset import load_data  # noqa: E402
from finsent.training.runner import execute, run_dir_for  # noqa: E402
from finsent.utils.io import read_csv, read_json, write_csv  # noqa: E402

LR = 3e-3


def main() -> None:
    cfg = load_yaml("configs/experiment.yaml")
    runs = read_csv(resolve_path(cfg["output_dir"]) / "runs.csv", dtype={"run_id": str}).set_index("run_id")
    here = copy.deepcopy(cfg)
    here["output_dir"] = "outputs/parity/collapse"
    here["local_model_dir"] = "models"
    specs = [s for s in expand_grid(cfg) if s.strategy == "lora" and abs(s.lr - LR) < 1e-12 and s.run_id in runs.index]
    manifest, data_version, subsets = load_data(here)
    print(execute(specs, here, manifest, data_version, subsets=subsets))
    rows = []
    for s in specs:
        d = run_dir_for(here, s.run_id)
        res = read_json(d / "result.json")
        ep = read_csv(d / "epoch_metrics.csv")
        rows.append({"run_id": s.run_id, "model": s.model, "fraction": s.fraction, "seed": s.seed,
                     "round1_val_f1": runs.loc[s.run_id, "val_macro_f1"], "here_val_f1": res.get("val_macro_f1"),
                     "here_per_epoch": ";".join(f"{v:.3f}" for v in ep["val_macro_f1"]),
                     "round1_selected": bool(runs.loc[s.run_id].get("selected", False))})
    out = resolve_path("outputs/parity/collapse_check.csv")
    write_csv(__import__("pandas").DataFrame(rows), out)
    for r in rows:
        print(f"{r['run_id']:32s} round1 {r['round1_val_f1']:.3f} here {r['here_val_f1']:.3f}  epochs {r['here_per_epoch']}"
              f"{'  (selected in round 1)' if r['round1_selected'] else ''}")


if __name__ == "__main__":
    main()
