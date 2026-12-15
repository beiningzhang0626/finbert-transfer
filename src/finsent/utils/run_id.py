"""Deterministic, human-readable run IDs."""

from __future__ import annotations


def format_lr(lr: float) -> str:
    """1e-4 -> '1e-04', 2.5e-4 -> '2.5e-04' (no rounding collisions)."""
    mantissa, exponent = f"{lr:e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent):+03d}".replace("+", "")


def fraction_tag(fraction: float) -> str:
    """1.0 -> 'f100', 0.25 -> 'f025'."""
    return f"f{round(fraction * 100):03d}"


def make_run_id(model: str, fraction: float, strategy: str, seed: int, lr: float) -> str:
    return f"{model}_{fraction_tag(fraction)}_{strategy}_lr{format_lr(lr)}_s{seed}"
