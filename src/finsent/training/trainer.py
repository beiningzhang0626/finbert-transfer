"""One training run: fixed number of epochs, validation after each, keep the best epoch's trainable weights."""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..config import run_config_hash, strategy_kind
from ..evaluation.metrics import classification_metrics
from ..evaluation.predict import predict_logits
from ..modeling.strategies import build_head, build_model
from ..utils.io import write_csv, write_json
from ..utils.provenance import now_utc
from ..utils.seeding import make_generator, set_seed
from .dataset import build_dataset, make_collate, select_eval, select_train
from .features import FeatureBatches


class RunLogger:
    def __init__(self, path: Path, echo=print):
        self.path, self.echo = path, echo

    def __call__(self, msg: str) -> None:
        line = f"[{now_utc()}] {msg}"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.echo:
            self.echo(line)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")  # Apple GPU; not tested in this project
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    return torch.device(name)


def param_groups(model: torch.nn.Module, weight_decay: float, no_decay_bias_and_norm: bool) -> list[dict]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_norm_or_bias = name.endswith(".bias") or "LayerNorm" in name or "layer_norm" in name
        (no_decay if no_decay_bias_and_norm and is_norm_or_bias else decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return [g for g in groups if g["params"]]


def make_scheduler(optimizer: torch.optim.Optimizer, kind: str, total_steps: int, warmup_steps: int):
    """Linear warmup from 0, then linear decay to 0 ('linear') or constant ('constant')."""

    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return step / warmup_steps
        if kind == "constant":
            return 1.0
        if kind == "linear":
            return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
        raise ValueError(f"unknown scheduler {kind!r}")

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def is_better(row: dict[str, Any], best: dict[str, Any] | None) -> bool:
    """Higher val macro-F1 wins; tie -> lower val loss; still tied -> keep the earlier epoch."""
    if best is None:
        return True
    f, bf = round(row["val_macro_f1"], 10), round(best["val_macro_f1"], 10)
    if f != bf:
        return f > bf
    return round(row["val_loss"], 10) < round(best["val_loss"], 10)


def train_run(run_cfg: dict[str, Any], manifest: pd.DataFrame, run_dir: Path, device_name: str | None = None, echo=print,
              subsets: pd.DataFrame | None = None, features=None) -> dict[str, Any]:
    """`subsets`: per-seed train subsets (round 2). `features`: a FeatureStore, needed when the strategy sets cached_features."""
    if not run_cfg["strategy_config"].get("cached_features"):
        return _train_run(run_cfg, manifest, run_dir, device_name, echo, subsets, features)
    features.get(run_cfg["model_key"])  # extract the features (if missing) before limiting the threads
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # a head on 16 x 768 inputs: thread hand-off costs more than it saves (2x faster with one thread)
    try:
        return _train_run(run_cfg, manifest, run_dir, device_name, echo, subsets, features)
    finally:
        torch.set_num_threads(threads)


def _train_run(run_cfg: dict[str, Any], manifest: pd.DataFrame, run_dir: Path, device_name: str | None, echo,
               subsets: pd.DataFrame | None, features) -> dict[str, Any]:
    tcfg, scfg = run_cfg["training"], run_cfg["strategy_config"]
    kind, cached = strategy_kind(run_cfg["strategy"], scfg), bool(scfg.get("cached_features"))
    config_hash = run_config_hash(run_cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("result.json", "best_trainable.pt", "epoch_metrics.csv", "train.log"):
        (run_dir / stale).unlink(missing_ok=True)
    log = RunLogger(run_dir / "train.log", echo)
    write_json({"run_id": run_cfg["run_id"], "config_hash": config_hash, "created_utc": now_utc(), "run_config": run_cfg}, run_dir / "config.json")

    started, t0 = now_utc(), time.time()
    set_seed(int(run_cfg["seed"]), bool(tcfg.get("deterministic", True)))
    train_df = select_train(manifest, float(run_cfg["fraction"]), int(run_cfg["seed"]), subsets)
    val_df = select_eval(manifest, "pb_val")
    if cached:  # the head alone on stored eval-mode [CLS] vectors; tiny, so it trains on the CPU unless a device is forced
        device = resolve_device(device_name or "cpu")
        fmeta = features.get(run_cfg["model_key"])["meta"]
        model, counts = build_head(run_cfg, int(fmeta["hidden_size"]))
        meta = {**fmeta, "trainable_params": counts["trainable_params"],
                "total_params": counts["total_params"] + int(fmeta["encoder_params"])}
        model.to(device)
        loaders = []
        for df, bs, shuffle in ((train_df, int(tcfg["batch_size"]), True), (val_df, int(tcfg["eval_batch_size"]), False)):
            x, _, truncated = features.lookup(run_cfg["model_key"], df["sample_id"])
            y = torch.tensor(df["label_id"].astype(int).to_numpy(), dtype=torch.long)
            loaders.append((FeatureBatches(x.to(device), y.to(device), bs, shuffle, make_generator(int(run_cfg["seed"])) if shuffle else None),
                            {"n_truncated": int(truncated.sum())}))
        (train_loader, train_stats), (val_loader, val_stats) = loaders
    else:
        device = resolve_device(device_name or tcfg.get("device", "auto"))
        model, tokenizer, meta = build_model(run_cfg)
        model.to(device)
        max_len = int(tcfg["max_length"])
        train_ds, train_stats = build_dataset(train_df, tokenizer, max_len)
        val_ds, val_stats = build_dataset(val_df, tokenizer, max_len)
        collate = make_collate(tokenizer.pad_token_id)
        train_loader = DataLoader(train_ds, batch_size=int(tcfg["batch_size"]), shuffle=True, generator=make_generator(int(run_cfg["seed"])),
                                  collate_fn=collate, num_workers=int(tcfg.get("num_workers", 0)))
        val_loader = DataLoader(val_ds, batch_size=int(tcfg["eval_batch_size"]), shuffle=False, collate_fn=collate)
    log(f"{run_cfg['run_id']}: device={device} trainable={meta['trainable_params']:,} total={meta['total_params']:,} "
        f"lowercase={meta['tokenizer_lowercases']} source={meta['source']}@{meta['revision']}{' (cached features)' if cached else ''}")

    optimizer = torch.optim.AdamW(param_groups(model, float(tcfg["weight_decay"]), bool(tcfg.get("no_decay_bias_and_norm", True))), lr=float(run_cfg["lr"]))
    # Epoch budget: the strategy's max_epochs (else training.max_epochs), raised so that a small train set still gets min_steps updates.
    epochs = int(scfg.get("max_epochs", tcfg["max_epochs"]))
    epochs = max(epochs, math.ceil(int(tcfg.get("min_steps", 0)) / len(train_loader)))
    total_steps = epochs * len(train_loader)
    warmup_steps = math.ceil(float(tcfg.get("warmup_ratio", 0.0)) * total_steps)
    scheduler = make_scheduler(optimizer, tcfg.get("scheduler", "linear"), total_steps, warmup_steps)
    use_fp16 = bool(tcfg.get("fp16", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    trainable = [p for p in model.parameters() if p.requires_grad]
    grad_clip = tcfg.get("grad_clip")
    gold_val = val_df["label_id"].astype(int).to_numpy()
    log(f"train={len(train_df)} (truncated {train_stats['n_truncated']}) val={len(val_df)} (truncated {val_stats['n_truncated']}) "
        f"epochs={epochs} steps={total_steps} warmup={warmup_steps}")

    best, best_state, rows = None, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        if kind == "head_only" and tcfg.get("freeze_encoder_dropout") and model.encoder is not None:
            model.encoder.eval()
        t_epoch, loss_sum, n_seen = time.time(), 0.0, 0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, enabled=use_fp16):
                logits = model(**batch)
            loss = F.cross_entropy(logits.float(), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, float(grad_clip))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(labels)
            n_seen += len(labels)
        logits, val_loss = predict_logits(model, val_loader, device, use_fp16)
        m = classification_metrics(gold_val, logits.argmax(axis=1))
        row = {"run_id": run_cfg["run_id"], "epoch": epoch, "train_loss": loss_sum / max(1, n_seen), "val_loss": val_loss,
               "val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"], "lr_end": scheduler.get_last_lr()[0],
               "epoch_seconds": round(time.time() - t_epoch, 2)}
        rows.append(row)
        improved = is_better(row, best)
        if improved:
            best, best_state = row, model.trainable_state_dict()
        log(f"epoch {epoch}: train_loss={row['train_loss']:.4f} val_loss={val_loss:.4f} val_macro_f1={m['macro_f1']:.4f}{' *' if improved else ''}")

    torch.save({"state_dict": best_state, "epoch": best["epoch"], "run_id": run_cfg["run_id"], "config_hash": config_hash}, run_dir / "best_trainable.pt")
    write_csv(pd.DataFrame(rows), run_dir / "epoch_metrics.csv")
    result = {
        "run_id": run_cfg["run_id"], "model": run_cfg["model_key"], "fraction": run_cfg["fraction"], "strategy": run_cfg["strategy"],
        "seed": run_cfg["seed"], "lr": run_cfg["lr"], "status": "completed", "best_epoch": best["epoch"],
        "val_macro_f1": best["val_macro_f1"], "val_accuracy": best["val_accuracy"], "val_loss": best["val_loss"],
        "trainable_params": meta["trainable_params"], "total_params": meta["total_params"], "n_train": len(train_df),
        "n_val": len(val_df), "n_epochs": epochs, "n_steps": total_steps, "train_truncated": train_stats["n_truncated"],
        "val_truncated": val_stats["n_truncated"], "train_seconds": round(time.time() - t0, 1), "device": str(device),
        "config_hash": config_hash, "data_version": run_cfg["data_version"], "model_source": meta["source"],
        "model_revision": meta["commit_hash"], "tokenizer_lowercases": meta["tokenizer_lowercases"],
        "started_utc": started, "finished_utc": now_utc(),
    }
    write_json(result, run_dir / "result.json")  # written last: marks the run as complete
    del model, optimizer, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
