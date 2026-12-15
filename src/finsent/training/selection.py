"""Pick one checkpoint per (model, fraction, strategy, seed) by validation macro-F1.

The candidates are every (learning rate, epoch) of the group; each run already kept its best epoch with
the same rule, so choosing the best run gives the best (lr, epoch). Order:
  1. higher val macro-F1   2. lower val loss   3. earlier epoch   4. smaller learning rate

`lr_grid_position` records whether the chosen learning rate is the smallest ("bottom") or largest ("top")
of the group's grid; configs/experiment.yaml says what to do when a selection sits at an edge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GROUP = ["model", "fraction", "strategy", "seed"]


def grid_position(lr: float, grid: list[float]) -> str:
    """'top', 'bottom', 'interior', or 'only' (a grid with one value)."""
    grid = sorted(float(x) for x in grid)
    if len(grid) < 2:
        return "only"
    if np.isclose(lr, grid[-1]):
        return "top"
    if np.isclose(lr, grid[0]):
        return "bottom"
    return "interior"


def select_best(runs: pd.DataFrame, allow_incomplete: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Return (selected rows, problems). A group with an unfinished run is skipped unless allow_incomplete."""
    problems, chosen, position = [], [], {}
    for key, g in runs.groupby(GROUP, sort=True):
        done = g[g["status"] == "completed"]
        if len(done) < len(g):
            msg = f"{dict(zip(GROUP, key))}: {len(done)}/{len(g)} runs completed"
            if not allow_incomplete or done.empty:
                problems.append(msg + " -> not selected")
                continue
            problems.append(msg + " -> selected among completed runs")
        ranked = done.assign(
            _f1=done["val_macro_f1"].astype(float).round(10),
            _loss=done["val_loss"].astype(float).round(10),
        ).sort_values(["_f1", "_loss", "best_epoch", "lr"], ascending=[False, True, True, True], kind="stable")
        best = ranked.iloc[0]
        chosen.append(best["run_id"])
        position[best["run_id"]] = grid_position(float(best["lr"]), g["lr"].astype(float).tolist())
    selected = runs[runs["run_id"].isin(chosen)].copy()
    selected["lr_grid_position"] = selected["run_id"].map(position)
    return selected.sort_values(GROUP, kind="stable").reset_index(drop=True), problems


def edge_notes(selected: pd.DataFrame, extensions_used: dict[str, int] | None = None, max_extensions: int = 2) -> list[str]:
    """One line per strategy whose selections sit at a grid edge (the grid-edge rule in the experiment config)."""
    notes = []
    if selected.empty or "lr_grid_position" not in selected.columns:
        return notes
    used = extensions_used or {}
    for (strategy, side), g in selected[selected["lr_grid_position"].isin(["top", "bottom"])].groupby(["strategy", "lr_grid_position"]):
        lr = float(g["lr"].iloc[0])
        groups = ", ".join(f"{r.model}/f{round(r.fraction * 100):03d}/s{r.seed}" for r in g.itertuples())
        head = f"grid edge ({side}): {strategy} picked lr {lr:g} in {len(g)} group(s) [{groups}]; "
        n = int(used.get(strategy, 0))
        if n >= max_extensions:
            notes.append(head + f"{n} of {max_extensions} extensions used -> no further extension, report as a limitation")
        else:
            nxt = lr * 3 if side == "top" else lr / 3
            notes.append(head + f"rule: add {nxt:.0e} to strategies.{strategy}.learning_rates "
                                f"(extension {n + 1} of {max_extensions}; then update selection.grid_extensions_used)")
    return notes


def convergence(selected: pd.DataFrame, epochs: pd.DataFrame, max_last_share: float = 0.2, max_late_gain: float = 0.003) -> tuple[pd.DataFrame, list[str]]:
    """Did the selected runs stop improving? One row per (strategy, model, fraction), notes per (strategy, model).

    last_epoch_share: share of selections whose best epoch is the run's final epoch.
    late_gain: validation macro-F1 averaged over the last fifth of the epochs minus the fifth before it,
    averaged over the selected runs. A (strategy, model) passes when both are within the limits.
    """
    if selected.empty or epochs.empty:
        return pd.DataFrame(), []
    rows = []
    by_run = {run_id: g.sort_values("epoch")["val_macro_f1"].to_numpy(dtype=float) for run_id, g in epochs[epochs["run_id"].isin(selected["run_id"])].groupby("run_id")}
    for r in selected.itertuples():
        f1 = by_run.get(r.run_id)
        if f1 is None:
            continue
        k = max(1, len(f1) // 5)
        gain = float(f1[-k:].mean() - f1[-2 * k:-k].mean()) if len(f1) >= 2 * k else np.nan
        rows.append({"strategy": r.strategy, "model": r.model, "fraction": r.fraction, "n_epochs": len(f1),
                     "at_last_epoch": int(r.best_epoch) == len(f1), "late_gain": gain})
    d = pd.DataFrame(rows)
    agg = dict(n=("at_last_epoch", "size"), n_epochs=("n_epochs", "max"), last_epoch_share=("at_last_epoch", "mean"), late_gain=("late_gain", "mean"))
    table = d.groupby(["strategy", "model", "fraction"], sort=True).agg(**agg).reset_index()
    notes = []
    for r in d.groupby(["strategy", "model"], sort=True).agg(**agg).reset_index().itertuples():
        ok = r.last_epoch_share <= max_last_share and not r.late_gain > max_late_gain
        if not ok:
            notes.append(f"not converged: {r.strategy}/{r.model}: {r.last_epoch_share:.0%} of {r.n} selections at the last epoch "
                         f"(limit {max_last_share:.0%}), late gain {r.late_gain:+.4f} (limit {max_late_gain})")
    return table, notes
