"""Inference helpers and checkpoint reloading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .. import LABELS
from ..modeling.strategies import build_head, build_model
from ..training.dataset import build_dataset, make_collate
from ..utils.io import read_json


@torch.no_grad()
def predict_logits(model: torch.nn.Module, loader: DataLoader, device: torch.device, fp16: bool = False) -> tuple[np.ndarray, float | None]:
    """Logits for every example (loader order) and the mean cross-entropy if labels are present."""
    model.eval()
    chunks, loss_sum, n = [], 0.0, 0
    for batch in loader:
        labels = batch.pop("labels", None)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, enabled=fp16 and device.type == "cuda"):
            logits = model(**batch).float()
        chunks.append(logits.cpu())
        if labels is not None:
            loss_sum += F.cross_entropy(logits, labels.to(device), reduction="sum").item()
            n += len(labels)
    logits = torch.cat(chunks).numpy() if chunks else np.zeros((0, len(LABELS)), dtype=np.float32)
    return logits, (loss_sum / n if n else None)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load_run_model(run_dir: Path, device: torch.device) -> tuple[torch.nn.Module, Any, dict[str, Any]]:
    """Rebuild the model of a finished run and load its best-epoch trainable weights."""
    run_cfg = read_json(run_dir / "config.json")["run_config"]
    model, tokenizer, meta = build_model(run_cfg)
    ckpt = torch.load(run_dir / "best_trainable.pt", map_location="cpu", weights_only=True)
    model.load_trainable_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, tokenizer, {"run_config": run_cfg, "model_meta": meta, "best_epoch": int(ckpt["epoch"])}


def _frame(sample_ids, logits: np.ndarray, n_tokens, truncated) -> pd.DataFrame:
    probs = softmax(logits)
    out = pd.DataFrame({"sample_id": np.asarray(sample_ids), "pred": [LABELS[i] for i in probs.argmax(axis=1)]})
    for i, label in enumerate(LABELS):
        out[f"p_{label}"] = probs[:, i].round(6)
    for i, label in enumerate(LABELS):  # unrounded scores for calibration and prior correction
        out[f"logit_{label}"] = logits[:, i].round(5)
    out["n_tokens"] = np.asarray(n_tokens)
    out["truncated"] = np.asarray(truncated)
    return out


def predict_frame(model: torch.nn.Module, tokenizer: Any, df: pd.DataFrame, max_length: int, batch_size: int,
                  device: torch.device, fp16: bool = False) -> pd.DataFrame:
    """Per-example predictions: pred label, class probabilities, logits, token length, truncation flag."""
    ds, stats = build_dataset(df, tokenizer, max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_collate(tokenizer.pad_token_id))
    logits, _ = predict_logits(model, loader, device, fp16)
    return _frame(df["sample_id"].to_numpy(), logits, stats["lengths"], stats["truncated"])


def load_run_head(run_dir: Path, hidden_size: int) -> tuple[torch.nn.Module, int]:
    """The head of a run trained on cached features, with its best-epoch weights (CPU)."""
    run_cfg = read_json(run_dir / "config.json")["run_config"]
    model, _ = build_head(run_cfg, hidden_size)
    ckpt = torch.load(run_dir / "best_trainable.pt", map_location="cpu", weights_only=True)
    model.load_trainable_state_dict(ckpt["state_dict"])
    model.eval()
    return model, int(ckpt["epoch"])


@torch.no_grad()
def predict_frame_cached(head: torch.nn.Module, features, model_key: str, df: pd.DataFrame) -> pd.DataFrame:
    """predict_frame for a cached-feature head: same columns, no encoder pass."""
    x, n_tokens, truncated = features.lookup(model_key, df["sample_id"])
    return _frame(df["sample_id"].to_numpy(), head(features=x).float().numpy(), n_tokens, truncated)
