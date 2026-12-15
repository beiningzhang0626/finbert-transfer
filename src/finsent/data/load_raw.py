"""Read the raw datasets into flat tables with stable source IDs.

Source IDs
  PhraseBank:  pb_{line:05d}                    (1-based line number in Sentences_50Agree.txt)
  FiQA record: fiqa_{type}_{json key, 0-padded}  (one JSON entry = one text)
  FiQA annot.: {record_id}#{index in "info"}     (one target-level sentiment score)

`order` is a per-dataset integer; "lowest source ID" means lowest order.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd

from .. import LABELS
from ..config import resolve_path


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sources(sources: dict) -> dict[str, str]:
    """Check every raw file exists and matches its pinned SHA256. Returns name -> sha256."""
    out = {}
    for name, src in sources.items():
        path = resolve_path(src["dest"])
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run scripts/download_data.py first")
        digest = sha256_file(path)
        expected = src.get("sha256")
        if expected and digest != expected:
            raise ValueError(f"{path}: sha256 {digest} does not match the pinned {expected}")
        out[name] = digest
    return out


def load_phrasebank(zip_path: str | Path, member: str, encoding: str = "latin-1") -> pd.DataFrame:
    """One row per non-empty line: source_id, order, text, label, text_type."""
    with zipfile.ZipFile(resolve_path(zip_path)) as zf:
        raw = zf.read(member)
    rows = []
    for line_no, line in enumerate(raw.decode(encoding).splitlines(), start=1):
        if not line.strip():
            continue
        if "@" not in line:
            raise ValueError(f"PhraseBank line {line_no} has no '@' separator: {line!r}")
        sentence, label = line.rsplit("@", 1)  # the label follows the LAST '@'
        label = label.strip().lower()
        if label not in LABELS:
            raise ValueError(f"PhraseBank line {line_no}: unknown label {label!r}")
        rows.append({"source_id": f"pb_{line_no:05d}", "order": line_no, "text": sentence.strip(), "label": label, "text_type": "news"})
    return pd.DataFrame(rows)


class _PairsDict(dict):
    """JSON object that also remembers duplicate keys (json.load silently keeps only the last)."""

    pairs: list


def _pairs_hook(pairs):
    d = _PairsDict(pairs)
    d.pairs = pairs
    return d


def _pad_key(key: str) -> str:
    return key.zfill(6) if key.isdigit() else key


def load_fiqa(files: dict[str, str | Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (records, annotations).

    records:     record_id, order, text_type, json_key, text
    annotations: annotation_id, record_id, order, info_index, text_type, target, score_raw, aspects, snippets
    """
    type_order = {t: i for i, t in enumerate(files)}
    records, annotations = [], []
    for text_type, path in files.items():
        with open(resolve_path(path), encoding="utf-8") as f:
            top = json.load(f, object_pairs_hook=_pairs_hook)
        seen: dict[str, int] = {}
        for key, rec in top.pairs:
            n = seen.get(key, 0)
            seen[key] = n + 1
            record_id = f"fiqa_{text_type}_{_pad_key(key)}" + (f"_dup{n}" if n else "")
            sort_key = (type_order[text_type], int(key) if key.isdigit() else float("inf"), key, n)
            records.append({"record_id": record_id, "sort_key": sort_key, "text_type": text_type, "json_key": key, "text": str(rec["sentence"]).strip()})
            for i, info in enumerate(rec.get("info") or []):
                annotations.append(
                    {
                        "annotation_id": f"{record_id}#{i}",
                        "record_id": record_id,
                        "info_index": i,
                        "text_type": text_type,
                        "target": info.get("target"),
                        "score_raw": info.get("sentiment_score"),
                        "aspects": info.get("aspects"),
                        "snippets": info.get("snippets"),
                    }
                )
    records.sort(key=lambda r: r["sort_key"])
    rec_df = pd.DataFrame(records)
    rec_df["order"] = range(1, len(rec_df) + 1)
    rec_df = rec_df.drop(columns="sort_key")
    ann_df = pd.DataFrame(annotations)
    ann_df = ann_df.merge(rec_df[["record_id", "order"]], on="record_id", how="left")
    ann_df = ann_df.sort_values(["order", "info_index"], kind="stable").reset_index(drop=True)
    return rec_df, ann_df
