"""Cached [CLS] features for head-only training (round 2, B1).

With the encoder frozen and in eval mode, the final-layer [CLS] vector of a text never changes, so it is
computed once per model for every manifest text and stored at <output_dir>/features/<model>.npz. A cache is
valid for one model revision, data version and max_length; anything else raises (delete the file to rebuild).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..config import resolve_path
from ..modeling.classifier import load_backbone
from ..utils.provenance import now_utc
from .dataset import encode_texts, make_collate


class FeatureBatches:
    """Mini-batches {"features", "labels"} from tensors already on the training device."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool = False, generator: torch.Generator | None = None):
        self.x, self.y, self.batch_size, self.shuffle, self.generator = x, y, batch_size, shuffle, generator

    def __len__(self) -> int:
        return -(-len(self.x) // self.batch_size)

    def __iter__(self):
        n = len(self.x)
        order = torch.randperm(n, generator=self.generator) if self.shuffle else torch.arange(n)
        for i in range(0, n, self.batch_size):
            idx = order[i:i + self.batch_size].to(self.x.device)
            yield {"features": self.x[idx], "labels": self.y[idx]}


class FeatureStore:
    def __init__(self, cfg: dict, manifest: pd.DataFrame, data_version: str, device: str | None = None, echo=print):
        self.cfg, self.manifest, self.device, self.echo = cfg, manifest, device, echo
        self.data_version = data_version.split("+")[0]  # features depend on the manifest, not on the train subsets
        self.dir = resolve_path(cfg["output_dir"]) / "features"
        self._loaded: dict[str, dict[str, Any]] = {}

    def _key(self, model_key: str) -> dict[str, Any]:
        return {"revision": self.cfg["models"][model_key].get("revision"), "data_version": self.data_version,
                "max_length": int(self.cfg["training"]["max_length"])}

    def get(self, model_key: str) -> dict[str, Any]:
        """{"x": float32 [n, hidden], "n_tokens", "truncated", "row": sample_id -> row, "meta"}; extracted on first use."""
        if model_key not in self._loaded:
            path = self.dir / f"{model_key}.npz"
            if not path.exists():
                self._extract(model_key, path)
            z = np.load(path, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            stale = {k: (meta.get(k), v) for k, v in self._key(model_key).items() if meta.get(k) != v}
            if stale:
                raise RuntimeError(f"{path} was built for other settings (cached, wanted): {stale}; delete it to rebuild")
            self._loaded[model_key] = {"x": z["x"], "n_tokens": z["n_tokens"], "truncated": z["truncated"],
                                       "row": {s: i for i, s in enumerate(z["sample_id"].tolist())}, "meta": meta}
        return self._loaded[model_key]

    def lookup(self, model_key: str, sample_ids) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """(features, token counts, truncation flags) for the given samples, in their order."""
        f = self.get(model_key)
        rows = np.array([f["row"][s] for s in sample_ids], dtype=np.int64)
        return torch.from_numpy(f["x"][rows]), f["n_tokens"][rows], f["truncated"][rows]

    @torch.no_grad()
    def _extract(self, model_key: str, path: Path) -> None:
        from .trainer import resolve_device

        tcfg = self.cfg["training"]
        device = resolve_device(self.device or tcfg.get("device", "auto"))
        tokenizer, encoder, meta = load_backbone(self.cfg["models"][model_key], model_key, self.cfg.get("local_model_dir"))
        encoder.to(device).eval()
        enc, lengths, truncated = encode_texts(self.manifest["text"].tolist(), tokenizer, int(tcfg["max_length"]))
        collate, n, bs, chunks = make_collate(tokenizer.pad_token_id), len(lengths), int(tcfg["eval_batch_size"]), []
        for i in range(0, n, bs):
            batch = collate([{k: v[j] for k, v in enc.items()} for j in range(i, min(i + bs, n))])
            out = encoder(**{k: v.to(device) for k, v in batch.items()})
            chunks.append(out.last_hidden_state[:, 0].float().cpu())
        info = {**self._key(model_key), "model_key": model_key, "source": meta["source"], "commit_hash": meta["commit_hash"],
                "hidden_size": meta["hidden_size"], "encoder_params": sum(p.numel() for p in encoder.parameters()),
                "tokenizer_lowercases": meta["tokenizer_lowercases"], "n": n, "device": str(device), "created_utc": now_utc()}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, x=torch.cat(chunks).numpy(), sample_id=self.manifest["sample_id"].to_numpy(dtype=str),
                 n_tokens=np.asarray(lengths, dtype=np.int32), truncated=np.asarray(truncated, dtype=bool), meta=json.dumps(info))
        os.replace(tmp, path)
        self.echo(f"features: {model_key} [CLS] vectors of {n} texts on {device} -> {path}")
        del encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
