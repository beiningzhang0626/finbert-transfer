"""Draw per-seed, nested, stratified train subsets for round 2 -> data.subsets of the config.

  python scripts/make_subsets.py --config configs/round2.yaml

For each seed, the train sentences of each class are shuffled once; the subset of fraction f is the first
round(f * n_class) of each class. Subsets of one seed are therefore nested, and both models share them.
The manifest and data_version are not touched. An existing file with different content is kept unless --force.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # make `finsent` importable without installing
from finsent.config import load_yaml, resolve_path  # noqa: E402
from finsent.data.splits import draw_subsets  # noqa: E402
from finsent.training.dataset import load_manifest  # noqa: E402
from finsent.utils.io import read_csv, write_csv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/round2.yaml")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    path = resolve_path(cfg["data"]["subsets"])
    manifest, _ = load_manifest(resolve_path(cfg["data"]["manifest"]))
    train = manifest[(manifest["source"] == "phrasebank") & (manifest["split"] == "train")]
    fractions = sorted({1.0, *map(float, cfg["fractions"])})
    subsets = draw_subsets(train, fractions, [int(s) for s in cfg["seeds"]], int(cfg["data"].get("subset_seed", 42)))
    if path.exists() and not args.force:
        old = read_csv(path, dtype={"sample_id": str})
        if not (old.shape == subsets.shape and (old.columns == subsets.columns).all() and np.allclose(old.iloc[:, 1:], subsets.iloc[:, 1:])
                and (old["sample_id"] == subsets["sample_id"]).all()):
            raise SystemExit(f"{path} exists with different subsets; finished runs depend on it. Use --force to replace it.")
    write_csv(subsets, path)
    first = subsets.merge(train[["sample_id", "label"]], on="sample_id")
    col = f"s{cfg['seeds'][0]}"
    for f in fractions:
        part = first[first[col] <= f + 1e-9]
        print(f"{round(f * 100):3d}%: n={len(part):4d}  " + "  ".join(f"{k}={v}" for k, v in part["label"].value_counts().sort_index().items()))
    print(f"{len(cfg['seeds'])} seeds x {len(fractions)} fractions -> {path}")


if __name__ == "__main__":
    main()
