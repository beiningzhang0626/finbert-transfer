"""Stratified, seeded, frozen splits and train subsets."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..utils.run_id import fraction_tag


def fraction_column(fraction: float) -> str:
    """Manifest column flagging membership in a train subset, e.g. 0.25 -> 'in_f025'."""
    return f"in_{fraction_tag(fraction)}"


def make_splits(df: pd.DataFrame, id_col: str, label_col: str, ratios: dict[str, float], seed: int) -> pd.Series:
    """Return split name (train/val/test) per row, stratified by label.

    Two calls of train_test_split: train vs (val+test), then val vs test.
    Rows are sorted by id first so the result does not depend on input order.
    """
    total = ratios["train"] + ratios["val"] + ratios["test"]
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"split ratios sum to {total}, not 1")
    ordered = df.sort_values(id_col, kind="stable")
    ids, labels = ordered[id_col].to_numpy(), ordered[label_col].to_numpy()
    held_out = ratios["val"] + ratios["test"]
    train_ids, rest_ids, _, rest_labels = train_test_split(ids, labels, test_size=held_out, stratify=labels, random_state=seed)
    val_ids, test_ids = train_test_split(rest_ids, test_size=ratios["test"] / held_out, stratify=rest_labels, random_state=seed)
    assignment = {**{i: "train" for i in train_ids}, **{i: "val" for i in val_ids}, **{i: "test" for i in test_ids}}
    return df[id_col].map(assignment)


def make_subset(train_df: pd.DataFrame, id_col: str, label_col: str, fraction: float, seed: int) -> set[str]:
    """Stratified subset of the train split (a fixed set shared by all models and seeds)."""
    if fraction >= 1.0:
        return set(train_df[id_col])
    ordered = train_df.sort_values(id_col, kind="stable")
    ids, labels = ordered[id_col].to_numpy(), ordered[label_col].to_numpy()
    subset_ids, _ = train_test_split(ids, train_size=fraction, stratify=labels, random_state=seed)
    return set(subset_ids)


def draw_subsets(train: pd.DataFrame, fractions: list[float], seeds: list[int], base_seed: int) -> pd.DataFrame:
    """Per-seed nested stratified subsets (round 2): column s<seed> = the smallest fraction containing the row.

    Per seed, each class is shuffled once and the subset of fraction f is its first round(f * n_class) rows.
    """
    train = train.sort_values("sample_id", kind="stable")
    fractions = sorted(float(f) for f in fractions)
    out = pd.DataFrame({"sample_id": train["sample_id"].to_numpy()})
    for seed in seeds:
        rng = np.random.default_rng([base_seed, seed])
        smallest = pd.Series(1.0, index=train["sample_id"].to_numpy())
        for _, ids in train.groupby("label", sort=True)["sample_id"]:
            order = rng.permutation(ids.to_numpy())
            for f in reversed(fractions):  # largest first, so the smallest containing fraction is written last
                smallest[order[: int(np.floor(f * len(order) + 0.5))]] = f
        out[f"s{seed}"] = smallest.to_numpy()
    return out


def ids_hash(df: pd.DataFrame) -> str:
    """Hash of (sample_id, label, normalized-text hash) over a set of rows, order-independent."""
    lines = sorted(f"{r.sample_id}\t{r.label}\t{r.text_norm_hash}" for r in df.itertuples())
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def split_hashes(manifest: pd.DataFrame, fractions: list[float]) -> dict[str, str]:
    pb = manifest[manifest["source"] == "phrasebank"]
    out = {f"pb_{s}": ids_hash(pb[pb["split"] == s]) for s in ("train", "val", "test")}
    for f in fractions:
        col = fraction_column(f)
        out[f"pb_train_{fraction_tag(f)}"] = ids_hash(pb[pb[col].fillna(False).astype(bool)])
    out["fiqa_eval"] = ids_hash(manifest[manifest["source"] == "fiqa"])
    return out
