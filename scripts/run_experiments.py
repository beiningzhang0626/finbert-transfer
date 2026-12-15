"""Train every run of the grid (resumable), then write runs.csv, epoch_metrics.csv and selected.csv.

  python scripts/run_experiments.py --dry-run                      # list the grid
  python scripts/run_experiments.py --only strategy=head_only      # train a slice
  python scripts/run_experiments.py --skip-train                   # only aggregate + select
"""

from __future__ import annotations

import argparse

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # make `finsent` importable without installing
from finsent.utils.io import configure_stdout  # noqa: E402

configure_stdout()

from finsent.config import expand_grid, load_yaml, resolve_path
from finsent.training.dataset import load_data
from finsent.training.runner import StaleRunError, collect, execute
from finsent.training.selection import convergence, edge_notes, select_best
from finsent.utils.io import write_csv, write_json
from finsent.utils.provenance import environment_snapshot
from finsent.config import PROJECT_ROOT


def parse_only(items: list[str]) -> dict[str, str]:
    out = {}
    for item in items:
        key, _, value = item.partition("=")
        if key not in ("model", "fraction", "strategy", "seed", "lr") or not value:
            raise SystemExit(f"bad --only {item!r}; use key=value with key in model/fraction/strategy/seed/lr")
        out[key] = value
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--only", action="append", default=[], help="filter, e.g. model=finbert (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--force", action="store_true", help="retrain finished or stale runs in the selection")
    ap.add_argument("--device", help="override training.device")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    grid = expand_grid(cfg)
    todo = expand_grid(cfg, parse_only(args.only))
    if args.dry_run:
        for s in todo:
            print(s.run_id)
        print(f"{len(todo)} of {len(grid)} runs; {len({s.group for s in grid})} selected checkpoints when complete")
        return

    manifest, data_version, subsets = load_data(cfg)
    if not args.skip_train:
        try:
            print(execute(todo, cfg, manifest, data_version, force=args.force, device=args.device, subsets=subsets))
        except StaleRunError as e:
            raise SystemExit(f"ERROR: {e}")

    out = resolve_path(cfg["output_dir"])
    runs, epochs = collect(grid, cfg, data_version)
    sel_cfg = cfg.get("selection", {}) or {}
    selected, problems = select_best(runs, bool(sel_cfg.get("allow_incomplete_groups", False)))
    runs["selected"] = runs["run_id"].isin(selected["run_id"])
    write_csv(runs, out / "runs.csv")
    write_csv(epochs, out / "epoch_metrics.csv")
    write_csv(selected, out / "selected.csv")
    write_json(environment_snapshot(PROJECT_ROOT), out / "env.json")
    print(runs["status"].value_counts().to_string())
    print(f"selected {len(selected)} checkpoints -> {out / 'selected.csv'}")
    for p in problems:
        print("note:", p)
    for n in edge_notes(selected, sel_cfg.get("grid_extensions_used"), int(sel_cfg.get("max_grid_extensions", 2))):
        print("NOTE:", n)
    gate = sel_cfg.get("convergence")
    if gate:  # round 2: report whether the selected runs had stopped improving (README, round-2 plan)
        table, notes = convergence(selected, epochs, float(gate["max_last_epoch_share"]), float(gate["max_late_gain"]))
        write_csv(table, out / "convergence.csv")
        for n in notes:
            print("NOTE:", n)
        print(f"convergence gate: {'FAILED for ' + str(len(notes)) + ' (strategy, model)' if notes else 'passed'} -> {out / 'convergence.csv'}")


if __name__ == "__main__":
    main()
