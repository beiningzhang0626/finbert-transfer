"""Classification metrics over a fixed label set (default: negative, neutral, positive).

F1 for a class with no gold and no predicted examples is 0 (sklearn zero_division=0), and it still
counts in the macro average, matching f1_score(average="macro", labels=range(k), zero_division=0).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .. import LABELS, NUM_LABELS


def confusion(gold: np.ndarray, pred: np.ndarray, k: int = NUM_LABELS) -> np.ndarray:
    """Rows = gold, columns = predicted."""
    gold, pred = np.asarray(gold, dtype=np.int64), np.asarray(pred, dtype=np.int64)
    return np.bincount(gold * k + pred, minlength=k * k).reshape(k, k)


def per_class_f1(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def macro_f1(gold: np.ndarray, pred: np.ndarray, k: int = NUM_LABELS) -> float:
    return float(per_class_f1(confusion(gold, pred, k)).mean())


def classification_metrics(gold: np.ndarray, pred: np.ndarray, labels: Sequence[str] = LABELS) -> dict[str, float]:
    """Label ids index `labels`."""
    cm = confusion(gold, pred, len(labels))
    f1 = per_class_f1(cm)
    n = int(cm.sum())
    out = {"n": n, "macro_f1": float(f1.mean()), "accuracy": float(np.trace(cm) / n) if n else 0.0}
    for i, label in enumerate(labels):
        out[f"f1_{label}"] = float(f1[i])
        out[f"support_{label}"] = int(cm[i].sum())
    return out
