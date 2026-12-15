"""Cleaning log, exclusion list, and split statistics."""

from __future__ import annotations

import pandas as pd

from .. import LABELS

LOG_COLUMNS = ["step", "dataset", "kind", "reason", "unit", "n_removed", "n_remaining", *LABELS, "headline", "post", "mixed_type", "note"]
EXCLUDED_COLUMNS = ["raw_id", "dataset", "step", "reason", "merged_into", "group_id", "text"]


class CleaningLog:
    """Rows of two kinds: 'removed' (how many items a rule took out) and 'snapshot' (what is left)."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def removed(self, step: str, dataset: str, reason: str, n: int, unit: str, note: str = "") -> None:
        self.rows.append({"step": step, "dataset": dataset, "kind": "removed", "reason": reason, "unit": unit, "n_removed": n, "note": note})

    def snapshot(self, step: str, dataset: str, df: pd.DataFrame, unit: str, note: str = "") -> None:
        row = {"step": step, "dataset": dataset, "kind": "snapshot", "reason": "", "unit": unit, "n_remaining": len(df), "note": note}
        if "label" in df.columns:
            counts = df["label"].value_counts()
            row.update({lab: int(counts.get(lab, 0)) for lab in LABELS})
        if "text_type" in df.columns and dataset == "fiqa":
            counts = df["text_type"].value_counts()
            row.update({"headline": int(counts.get("headline", 0)), "post": int(counts.get("post", 0)), "mixed_type": int(counts.get("mixed", 0))})
        self.rows.append(row)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=LOG_COLUMNS)


class ExcludedLog:
    """One row per raw item (PhraseBank line / FiQA record) that does not appear in the manifest as itself."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, raw_id: str, dataset: str, step: str, reason: str, text: str, merged_into: str = "", group_id: str = "") -> None:
        self.rows.append({"raw_id": raw_id, "dataset": dataset, "step": step, "reason": reason, "merged_into": merged_into, "group_id": group_id, "text": text})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=EXCLUDED_COLUMNS)


def split_stats(manifest: pd.DataFrame, subset_columns: list[str]) -> pd.DataFrame:
    """Class and text-type counts per split / subset / FiQA subgroup."""
    rows = []

    def add(name: str, part: pd.DataFrame) -> None:
        counts = part["label"].value_counts()
        types = part["text_type"].value_counts()
        rows.append({"set": name, "n": len(part), **{lab: int(counts.get(lab, 0)) for lab in LABELS},
                     "headline": int(types.get("headline", 0)), "post": int(types.get("post", 0))})

    pb = manifest[manifest["source"] == "phrasebank"]
    for s in ("train", "val", "test"):
        add(f"pb_{s}", pb[pb["split"] == s])
    for col in subset_columns:
        add(f"pb_train_{col.removeprefix('in_')}", pb[pb[col].fillna(False).astype(bool)])
    fq = manifest[manifest["source"] == "fiqa"]
    add("fiqa_all_retained", fq)
    primary = fq[fq["is_primary"].astype(bool)]
    add("fiqa_primary", primary)
    add("fiqa_primary_headline", primary[primary["text_type"] == "headline"])
    add("fiqa_primary_post", primary[primary["text_type"] == "post"])
    add("fiqa_one_annotation", fq[fq["is_one_annotation"].astype(bool)])
    add("fiqa_multi_target_agree", fq[fq["is_multi_target_agree"].astype(bool)])
    return pd.DataFrame(rows)
