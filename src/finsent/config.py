"""Config loading, path resolution, and experiment-grid expansion."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .utils.run_id import make_run_id

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the project root (absolute paths are kept)."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(resolve_path(path), encoding="utf-8") as f:
        return yaml.safe_load(f)


def stable_hash(obj: Any, length: int = 12) -> str:
    """Order-independent hash of a JSON-serialisable object."""
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


@dataclass(frozen=True)
class RunSpec:
    """One training trial: a cell of the experiment grid."""

    model: str
    fraction: float
    strategy: str
    seed: int
    lr: float

    @property
    def run_id(self) -> str:
        return make_run_id(self.model, self.fraction, self.strategy, self.seed, self.lr)

    @property
    def group(self) -> tuple[str, float, str, int]:
        """Selection group: the best (lr, epoch) is chosen within each group."""
        return (self.model, self.fraction, self.strategy, self.seed)


STRATEGY_KINDS = ("head_only", "lora")


def strategy_kind(name: str, strategy_cfg: dict[str, Any]) -> str:
    """How a strategy trains: `kind` in its config, else its name (round-1 configs have no `kind`)."""
    return strategy_cfg.get("kind", name)


def validate_experiment_config(cfg: dict[str, Any]) -> None:
    if not cfg.get("models"):
        raise ValueError("experiment config: 'models' is empty")
    if not cfg.get("seeds"):
        raise ValueError("experiment config: 'seeds' is empty")
    for f in cfg.get("fractions", []):
        if not 0 < float(f) <= 1:
            raise ValueError(f"experiment config: fraction {f} not in (0, 1]")
    for name, s in cfg.get("strategies", {}).items():
        if strategy_kind(name, s) not in STRATEGY_KINDS:
            raise ValueError(f"experiment config: strategy '{name}' needs kind in {STRATEGY_KINDS}")
        if s.get("cached_features") and strategy_kind(name, s) != "head_only":
            raise ValueError(f"experiment config: strategy '{name}': cached_features needs kind head_only")
        if not s.get("learning_rates"):
            raise ValueError(f"experiment config: strategy '{name}' has no learning_rates")
    a = cfg.get("analysis", {})
    for key in ("treatment", "baseline"):
        if a.get(key) not in cfg["models"]:
            raise ValueError(f"analysis.{key} must be one of the model keys {list(cfg['models'])}")


def expand_grid(cfg: dict[str, Any], only: dict[str, str] | None = None) -> list[RunSpec]:
    """All runs of the grid, in a fixed order, optionally filtered (values compared as strings).

    Strategies with `enabled: false` are left out. A filter value may list alternatives: strategy=a,b.
    """
    validate_experiment_config(cfg)
    specs = []
    for model in cfg["models"]:
        for fraction in cfg["fractions"]:
            for strategy, scfg in cfg["strategies"].items():
                if scfg.get("enabled", True) is False:
                    continue
                for seed in cfg["seeds"]:
                    for lr in scfg["learning_rates"]:
                        specs.append(RunSpec(model, float(fraction), strategy, int(seed), float(lr)))
    if only:
        specs = [s for s in specs if _matches(s, only)]
    return specs


def _matches(spec: RunSpec, only: dict[str, str]) -> bool:
    for key, values in only.items():
        actual = getattr(spec, key)
        options = str(values).split(",")
        if isinstance(actual, float):
            if not any(abs(actual - float(v)) <= 1e-12 for v in options):
                return False
        elif str(actual) not in options:
            return False
    return True


def run_config(cfg: dict[str, Any], spec: RunSpec, data_version: str) -> dict[str, Any]:
    """Everything that determines a run's result. Its hash detects stale runs."""
    strategy_cfg = {k: v for k, v in cfg["strategies"][spec.strategy].items() if k not in ("learning_rates", "enabled")}
    model_cfg = copy.deepcopy(cfg["models"][spec.model])
    return {
        "run_id": spec.run_id,
        "model_key": spec.model,
        "model": model_cfg,
        "local_model_dir": cfg.get("local_model_dir"),
        "fraction": spec.fraction,
        "strategy": spec.strategy,
        "strategy_config": strategy_cfg,
        "seed": spec.seed,
        "lr": spec.lr,
        "training": copy.deepcopy(cfg["training"]),
        "data_version": data_version,
    }


def run_config_hash(rc: dict[str, Any]) -> str:
    # device and worker count do not change results by design; leave them out of the hash
    rc = copy.deepcopy(rc)
    rc["training"].pop("device", None)
    rc["training"].pop("num_workers", None)
    rc.pop("local_model_dir", None)
    return stable_hash(rc)
