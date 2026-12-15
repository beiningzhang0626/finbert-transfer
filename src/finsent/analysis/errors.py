"""Reproducible error samples and model-disagreement lists for manual review."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.io import write_csv
from .gaps import subgroup_mask

REVIEW_COLUMNS = ["error_category", "notes"]  # filled by hand, e.g. negation / numeric change / slang / target ambiguity


def _condition(pred: pd.DataFrame, source: dict) -> pd.DataFrame:
    return pred[(pred["strategy"] == source["strategy"]) & np.isclose(pred["fraction"], float(source["fraction"]))
                & (pred["seed"] == int(source["seed"]))]


def write_error_samples(pred: pd.DataFrame, manifest: pd.DataFrame, models: list[str], source: dict, size: int, seed: int, out_dir: Path) -> list[Path]:
    """Up to `size` errors per model and eval set (FiQA: primary set), sampled with a fixed RNG."""
    cond = _condition(pred, source)
    if cond.empty:
        return []
    texts = manifest.set_index("sample_id")["text"]
    paths = []
    for eval_set, subgroup in (("pb_test", "all"), ("fiqa", "primary")):
        e = cond[cond["eval_set"] == eval_set]
        e = e[subgroup_mask(e, subgroup)] if len(e) else e
        wide = e.pivot_table(index="sample_id", columns="model", values="pred", aggfunc="first")
        for model in models:
            d = e[e["model"] == model].sort_values("sample_id")
            errors = d[d["gold"] != d["pred"]]
            rng = np.random.default_rng(seed)
            take = errors.iloc[np.sort(rng.choice(len(errors), size=min(size, len(errors)), replace=False))] if len(errors) else errors
            out = take[["sample_id", "text_type", "gold", "pred", "p_negative", "p_neutral", "p_positive"]].copy()
            out.insert(1, "text", out["sample_id"].map(texts))
            for other in models:
                if other != model and other in wide.columns:
                    out[f"pred_{other}"] = out["sample_id"].map(wide[other])
            for col in REVIEW_COLUMNS:
                out[col] = ""
            path = out_dir / f"errors_{model}_{eval_set}.csv"
            write_csv(out, path)
            paths.append(path)
        if len(models) == 2 and all(m in wide.columns for m in models):
            a, b = models
            gold = e.drop_duplicates("sample_id").set_index("sample_id")["gold"].reindex(wide.index)
            for winner, loser in ((a, b), (b, a)):
                mask = (wide[winner] == gold) & (wide[loser] != gold)
                dis = pd.DataFrame({"sample_id": wide.index[mask], "gold": gold[mask].to_numpy(),
                                    f"pred_{winner}": wide[winner][mask].to_numpy(), f"pred_{loser}": wide[loser][mask].to_numpy()})
                dis.insert(1, "text", dis["sample_id"].map(texts))
                for col in REVIEW_COLUMNS:
                    dis[col] = ""
                path = out_dir / f"disagree_{winner}_right_{loser}_wrong_{eval_set}.csv"
                write_csv(dis, path)
                paths.append(path)
    return paths
