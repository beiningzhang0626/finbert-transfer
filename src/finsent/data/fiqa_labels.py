"""FiQA score validation, three-class mapping, and per-text agreement rules."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class FiqaLabelConfig:
    neutral_band: float = 0.1
    score_min: float = -1.0
    score_max: float = 1.0


def parse_score(raw: Any) -> float | None:
    """Scores are strings in the JSON. Returns None if missing or not a finite number."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(str(raw).strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def is_valid_score(score: float | None, cfg: FiqaLabelConfig) -> bool:
    return score is not None and cfg.score_min <= score <= cfg.score_max


def score_to_label(score: float, neutral_band: float = 0.1) -> str:
    """negative: s < -band | neutral: -band <= s <= band | positive: s > band."""
    if score < -neutral_band:
        return "negative"
    if score > neutral_band:
        return "positive"
    return "neutral"


def label_group(annotations: list[dict], text_types: Iterable[str], cfg: FiqaLabelConfig) -> dict[str, Any]:
    """Decide whether one text (all its pooled annotations) is kept, and with which label.

    annotations: dicts with keys target_norm, score_raw (raw annotation records of every merged duplicate).
    Rules, in order:
      1. at least one annotation                      else no_annotation
      2. every score valid (finite, within range)     else invalid_score
      3. one text type                                else text_type_conflict
      4. identical annotations (same target, same score) are merged
      5. every mapped label agrees                    else label_conflict
    """
    n_raw = len(annotations)
    base: dict[str, Any] = {"n_raw_annotations": n_raw}
    if n_raw == 0:
        return {**base, "ok": False, "reason": "no_annotation"}
    scores = [parse_score(a["score_raw"]) for a in annotations]
    if not all(is_valid_score(s, cfg) for s in scores):
        return {**base, "ok": False, "reason": "invalid_score"}
    types = sorted(set(text_types))
    if len(types) != 1:
        return {**base, "ok": False, "reason": "text_type_conflict"}

    unique: list[tuple[str, float]] = []
    for a, s in zip(annotations, scores):
        key = (a["target_norm"], s)
        if key not in unique:
            unique.append(key)
    labels = sorted({score_to_label(s, cfg.neutral_band) for _, s in unique})
    if len(labels) != 1:
        return {**base, "ok": False, "reason": "label_conflict", "labels": labels}

    targets = list(dict.fromkeys(t for t, _ in unique))
    kept_scores = [s for _, s in unique]
    return {
        **base,
        "ok": True,
        "reason": None,
        "label": labels[0],
        "text_type": types[0],
        "n_unique_annotations": len(unique),
        "n_targets": len(targets),
        "targets": targets,
        "scores": kept_scores,
        "mean_score": sum(kept_scores) / len(kept_scores),
        "is_primary": len(targets) == 1,
        "is_one_annotation": n_raw == 1,
        "is_multi_target_agree": len(targets) > 1,
    }


def provisional_summary(annotations: list[dict], cfg: FiqaLabelConfig) -> str:
    """Short label/score summary for review files, e.g. 'positive [0.459]' or 'negative|neutral [-0.3; 0.05]'."""
    scores = [parse_score(a["score_raw"]) for a in annotations]
    labels = sorted({score_to_label(s, cfg.neutral_band) if is_valid_score(s, cfg) else "invalid" for s in scores})
    shown = "; ".join("?" if s is None else f"{s:g}" for s in scores)
    return f"{'|'.join(labels) or 'none'} [{shown}]"
