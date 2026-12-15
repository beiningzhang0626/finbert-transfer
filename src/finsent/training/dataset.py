"""Manifest access, tokenization, and batching."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import hashlib

from ..config import resolve_path
from ..data.splits import fraction_column
from ..utils.io import as_bool, read_csv, read_json

FLAG_COLUMNS = ("is_primary", "is_one_annotation", "is_multi_target_agree")


def load_manifest(path, split_hashes_path=None) -> tuple[pd.DataFrame, str | None]:
    """Manifest with boolean columns parsed. Also returns data_version from split_hashes.json."""
    df = read_csv(path, dtype={"sample_id": str, "text": str})
    for col in df.columns:
        if col.startswith("in_f") or col in FLAG_COLUMNS:
            df[col] = as_bool(df[col])
    version = read_json(split_hashes_path)["data_version"] if split_hashes_path else None
    return df, version


def load_subsets(path) -> tuple[pd.DataFrame, str]:
    """Per-seed nested train subsets (scripts/make_subsets.py) and a hash of their content.

    One row per train sentence; column s<seed> holds the smallest fraction whose subset contains it.
    """
    df = read_csv(path, dtype={"sample_id": str}).sort_values("sample_id").reset_index(drop=True)
    canonical_csv = df.to_csv(index=False, float_format="%.6f", lineterminator="\n")
    version = hashlib.sha256(canonical_csv.encode("utf-8")).hexdigest()[:8]
    return df.set_index("sample_id"), version


def load_data(cfg: dict) -> tuple[pd.DataFrame, str, pd.DataFrame | None]:
    """Manifest, data version, and per-seed subsets (None when the config has no data.subsets).

    With subsets the version is "<data_version>+<subsets hash>", so runs are tied to both files.
    """
    manifest, version = load_manifest(resolve_path(cfg["data"]["manifest"]), resolve_path(cfg["data"]["split_hashes"]))
    if not cfg["data"].get("subsets"):
        return manifest, version, None
    subsets, subsets_version = load_subsets(resolve_path(cfg["data"]["subsets"]))
    return manifest, f"{version}+{subsets_version}", subsets


def select_train(manifest: pd.DataFrame, fraction: float, seed: int | None = None, subsets: pd.DataFrame | None = None) -> pd.DataFrame:
    """Training rows. With `subsets`: the seed's own subset of that fraction; else the fixed manifest subset (round 1)."""
    train = manifest[(manifest["source"] == "phrasebank") & (manifest["split"] == "train")]
    if subsets is not None:
        col = f"s{seed}"
        if col not in subsets.columns:
            raise KeyError(f"no train subsets for seed {seed}; rerun scripts/make_subsets.py with this seed in the config")
        smallest = train["sample_id"].map(subsets[col])
        if smallest.isna().any() or not np.isclose(smallest.unique(), fraction).any():
            raise KeyError(f"train subsets do not cover fraction {fraction} for seed {seed}")
        return train[(smallest <= fraction + 1e-9).to_numpy()].reset_index(drop=True)
    if fraction >= 1.0:
        return train.reset_index(drop=True)
    col = fraction_column(fraction)
    if col not in manifest.columns:
        raise KeyError(f"manifest has no subset column {col}; add {fraction} to splits.train_fractions in configs/data.yaml")
    return train[train[col]].reset_index(drop=True)


def select_eval(manifest: pd.DataFrame, name: str) -> pd.DataFrame:
    if name in ("pb_val", "pb_test"):
        split = name.removeprefix("pb_")
        return manifest[(manifest["source"] == "phrasebank") & (manifest["split"] == split)].reset_index(drop=True)
    if name == "fiqa":
        return manifest[manifest["source"] == "fiqa"].reset_index(drop=True)
    raise ValueError(f"unknown eval set {name!r}")


def encode_texts(texts: list[str], tokenizer: Any, max_length: int) -> tuple[dict[str, list], list[int], list[bool]]:
    """Token IDs truncated to max_length, plus untruncated lengths and truncation flags."""
    full_lengths = [len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]]
    enc = tokenizer(texts, truncation=True, max_length=max_length)
    keep = {k: enc[k] for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc}
    return keep, full_lengths, [n > max_length for n in full_lengths]


class EncodedDataset(Dataset):
    def __init__(self, encodings: dict[str, list], labels: list[int] | None = None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, i: int) -> dict[str, Any]:
        item = {k: v[i] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        return item


def make_collate(pad_token_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        width = max(len(b["input_ids"]) for b in batch)
        out: dict[str, torch.Tensor] = {}
        for key, pad in (("input_ids", pad_token_id), ("attention_mask", 0), ("token_type_ids", 0)):
            if key in batch[0]:
                out[key] = torch.tensor([b[key] + [pad] * (width - len(b[key])) for b in batch], dtype=torch.long)
        if "labels" in batch[0]:
            out["labels"] = torch.tensor([b["labels"] for b in batch], dtype=torch.long)
        return out

    return collate


def build_dataset(df: pd.DataFrame, tokenizer: Any, max_length: int) -> tuple[EncodedDataset, dict[str, Any]]:
    enc, lengths, truncated = encode_texts(df["text"].tolist(), tokenizer, max_length)
    labels = df["label_id"].astype(int).tolist() if "label_id" in df.columns else None
    stats = {"n": len(df), "n_truncated": int(sum(truncated)), "max_tokens": max(lengths, default=0),
             "lengths": lengths, "truncated": truncated}
    return EncodedDataset(enc, labels), stats
