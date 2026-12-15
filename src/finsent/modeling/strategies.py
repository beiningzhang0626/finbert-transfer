"""Fine-tuning strategies by kind: head_only (frozen encoder) and lora (adapters on a frozen encoder)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .. import NUM_LABELS
from ..config import strategy_kind
from .classifier import CLSClassifier, load_backbone


def expected_lora_params(encoder: nn.Module, target_modules: list[str], r: int) -> int:
    """r * (in + out) for every nn.Linear whose name ends with a target module."""
    total = 0
    for name, module in encoder.named_modules():
        if isinstance(module, nn.Linear) and name.split(".")[-1] in target_modules:
            total += r * (module.in_features + module.out_features)
    return total


def apply_strategy(model: CLSClassifier, strategy: str, strategy_cfg: dict[str, Any], seed: int) -> dict[str, int]:
    """Freeze/wrap the encoder in place. Returns the expected trainable parameter count."""
    head_params = sum(p.numel() for p in model.head.parameters())
    kind = strategy_kind(strategy, strategy_cfg)
    if kind == "head_only":
        for p in (model.encoder.parameters() if model.encoder is not None else ()):
            p.requires_grad = False
        expected = head_params
    elif kind == "lora":
        from peft import LoraConfig, get_peft_model

        targets = list(strategy_cfg["target_modules"])
        r = int(strategy_cfg["r"])
        expected = head_params + expected_lora_params(model.encoder, targets, r)
        torch.manual_seed(seed)  # adapter init depends only on the seed, not on what ran before
        lora_cfg = LoraConfig(r=r, lora_alpha=int(strategy_cfg["alpha"]), lora_dropout=float(strategy_cfg["dropout"]),
                              target_modules=targets, bias="none")
        model.encoder = get_peft_model(model.encoder, lora_cfg)
        for name, p in model.encoder.named_parameters():
            p.requires_grad = "lora_" in name
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    for p in model.head.parameters():
        p.requires_grad = True
    return {"expected_trainable": expected}


def count_parameters(model: nn.Module) -> dict[str, int]:
    return {
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
    }


def _classifier(run_cfg: dict[str, Any], encoder: nn.Module | None, hidden_size: int) -> tuple[CLSClassifier, dict[str, int]]:
    tcfg, scfg = run_cfg["training"], run_cfg["strategy_config"]
    torch.manual_seed(run_cfg["seed"])  # same head init for both models at a given seed
    model = CLSClassifier(encoder, hidden_size, NUM_LABELS, float(tcfg["head_dropout"]), float(tcfg["head_init_std"]),
                          (scfg.get("head") or {}).get("hidden"))
    expected = apply_strategy(model, run_cfg["strategy"], scfg, run_cfg["seed"])
    counts = count_parameters(model)
    if counts["trainable_params"] != expected["expected_trainable"]:
        raise RuntimeError(f"trainable parameters {counts['trainable_params']} != expected {expected['expected_trainable']}")
    return model, counts


def build_model(run_cfg: dict[str, Any]) -> tuple[CLSClassifier, Any, dict[str, Any]]:
    """Tokenizer + classifier for one run config (see config.run_config)."""
    tokenizer, encoder, meta = load_backbone(run_cfg["model"], run_cfg["model_key"], run_cfg.get("local_model_dir"))
    model, counts = _classifier(run_cfg, encoder, encoder.config.hidden_size)
    return model, tokenizer, {**meta, **counts}


def build_head(run_cfg: dict[str, Any], hidden_size: int) -> tuple[CLSClassifier, dict[str, int]]:
    """The head alone, for training and prediction on cached [CLS] features (strategy option cached_features)."""
    return _classifier(run_cfg, None, hidden_size)
