"""Run many grid cells with resume: finished runs with an unchanged config are skipped."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import RunSpec, resolve_path, run_config, run_config_hash
from ..utils.io import read_csv, read_json, write_json
from ..utils.provenance import now_utc


class StaleRunError(RuntimeError):
    """A finished run exists but was trained with a different config or data version."""


def run_dir_for(cfg: dict, run_id: str) -> Path:
    return resolve_path(cfg["output_dir"]) / "runs" / run_id


def run_status(run_dir: Path, config_hash: str) -> str:
    """missing | completed | failed | stale"""
    result_path = run_dir / "result.json"
    if not result_path.exists():
        return "missing"
    result = read_json(result_path)
    if result.get("config_hash") != config_hash:
        return "stale"
    return "completed" if result.get("status") == "completed" else "failed"


def execute(specs: list[RunSpec], cfg: dict, manifest: pd.DataFrame, data_version: str, force: bool = False,
            device: str | None = None, echo=print, subsets: pd.DataFrame | None = None) -> dict[str, int]:
    from .features import FeatureStore  # torch is only needed when something actually trains
    from .trainer import train_run

    features = FeatureStore(cfg, manifest, data_version, device, echo)  # extracts on first use by a cached strategy

    counts = {"trained": 0, "skipped": 0, "failed": 0}
    for i, spec in enumerate(specs, 1):
        rc = run_config(cfg, spec, data_version)
        run_dir = run_dir_for(cfg, spec.run_id)
        status = run_status(run_dir, run_config_hash(rc))
        if status == "completed" and not force:
            counts["skipped"] += 1
            continue
        if status == "stale" and not force:
            raise StaleRunError(f"{spec.run_id}: finished with a different config or data version; use --force to retrain it")
        echo(f"[{i}/{len(specs)}] training {spec.run_id}")
        try:
            train_run(rc, manifest, run_dir, device, echo, subsets, features)
            counts["trained"] += 1
        except KeyboardInterrupt:
            raise
        except Exception as e:  # keep going; the run is marked failed and retried next time
            counts["failed"] += 1
            run_dir.mkdir(parents=True, exist_ok=True)
            write_json({"run_id": spec.run_id, "status": "failed", "config_hash": run_config_hash(rc),
                        "error": repr(e), "traceback": traceback.format_exc(), "finished_utc": now_utc()}, run_dir / "result.json")
            echo(f"FAILED {spec.run_id}: {e!r}")
    return counts


def collect(specs: list[RunSpec], cfg: dict, data_version: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """runs.csv rows (one per grid cell, including missing ones) and all per-epoch metrics."""
    rows, epochs = [], []
    for spec in specs:
        rc = run_config(cfg, spec, data_version)
        run_dir = run_dir_for(cfg, spec.run_id)
        status = run_status(run_dir, run_config_hash(rc))
        base: dict[str, Any] = {"run_id": spec.run_id, "model": spec.model, "fraction": spec.fraction,
                                "strategy": spec.strategy, "seed": spec.seed, "lr": spec.lr, "status": status}
        if status in ("completed", "failed"):
            result = read_json(run_dir / "result.json")
            base.update({k: v for k, v in result.items() if k not in ("traceback",)})
            base["status"] = status
        rows.append(base)
        if status == "completed" and (run_dir / "epoch_metrics.csv").exists():
            epochs.append(read_csv(run_dir / "epoch_metrics.csv", dtype={"run_id": str}))
    runs = pd.DataFrame(rows)
    epoch_df = pd.concat(epochs, ignore_index=True) if epochs else pd.DataFrame()
    return runs, epoch_df
