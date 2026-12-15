"""Logistic-regression probe on the cached round-2 [CLS] features (README, "Round-2 addendum").

  python scripts/probe_check.py --config configs/round2.yaml

Per model, fraction and seed: L2 logistic regression on the same eval-mode features and per-seed train subset as
the linear head, C chosen from 1e-3..1e3 on PhraseBank validation macro-F1. Writes
<output_dir>/secondary/probe_check.csv (one row per model, fraction, seed) and prints the comparison with the
selected linear heads. Diagnostic only: not a test, not used for any selection that is reported as a result.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finsent.config import load_yaml, resolve_path  # noqa: E402
from finsent.training.dataset import load_data, select_train  # noqa: E402
from finsent.utils.io import read_csv, write_csv  # noqa: E402

C_GRID = [10.0 ** k for k in range(-3, 4)]


def fit_probe(x_tr, y_tr, x_val, y_val):
    """Best (C, model, validation macro-F1) over C_GRID; ties go to the smaller C."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    best = None
    for c in C_GRID:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = LogisticRegression(C=c, max_iter=5000).fit(x_tr, y_tr)
        f1 = f1_score(y_val, m.predict(x_val), average="macro")
        if best is None or f1 > best[2] + 1e-12:
            best = (c, m, f1)
    return best


def main() -> None:
    from sklearn.metrics import f1_score
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/round2.yaml")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out = resolve_path(cfg["output_dir"])
    manifest, _, subsets = load_data(cfg)
    pb = manifest[manifest["source"] == "phrasebank"]
    rows = []
    for model in cfg["models"]:
        z = np.load(out / "features" / f"{model}.npz")
        pos = {s: i for i, s in enumerate(z["sample_id"])}
        feats = lambda ids: z["x"][[pos[s] for s in ids]]  # noqa: E731
        val, test = pb[pb["split"] == "val"], pb[pb["split"] == "test"]
        x_val, x_test = feats(val["sample_id"]), feats(test["sample_id"])
        for fraction in cfg["fractions"]:
            for seed in cfg["seeds"]:
                tr = select_train(manifest, float(fraction), int(seed), subsets)
                c, m, f1_val = fit_probe(feats(tr["sample_id"]), tr["label_id"].to_numpy(), x_val, val["label_id"].to_numpy())
                rows.append({"model": model, "fraction": float(fraction), "seed": int(seed), "C": c, "n_train": len(tr),
                             "probe_val_macro_f1": f1_val,
                             "probe_test_macro_f1": f1_score(test["label_id"], m.predict(x_test), average="macro")})
        print(f"{model}: done", flush=True)
    probe = pd.DataFrame(rows)
    sel = read_csv(out / "selected.csv")
    head = sel[sel["strategy"] == "head_only"][["model", "fraction", "seed", "val_macro_f1"]].rename(columns={"val_macro_f1": "head_val_macro_f1"})
    probe = probe.merge(head, on=["model", "fraction", "seed"], how="left")
    probe["head_minus_probe_val"] = probe["head_val_macro_f1"] - probe["probe_val_macro_f1"]
    write_csv(probe, out / "secondary" / "probe_check.csv")
    summ = probe.groupby(["model", "fraction"])[["probe_val_macro_f1", "head_val_macro_f1", "head_minus_probe_val", "probe_test_macro_f1"]].mean()
    print(summ.round(4).to_string())
    p100 = probe[probe["fraction"] == 1.0].pivot(index="seed", columns="model", values="probe_test_macro_f1")
    gap = p100["finbert"] - p100["bert"]
    print(f"probe gap on PhraseBank test, 100%: {gap.mean():+.4f} (SD {gap.std():.4f}, {int((gap > 0).sum())}/{len(gap)} seeds > 0)")


if __name__ == "__main__":
    main()
