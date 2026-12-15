"""Encoder + head on the final-layer [CLS] vector. The head is linear, or a one-hidden-layer MLP (round 2, B8).

The BERT pooler is deliberately not used: yiyanghkust/finbert-pretrain is an MLM checkpoint without
pooler weights, so a pooler would be randomly initialised (and frozen in head-only tuning) for FinBERT
but pretrained for BERT, which would bias the comparison.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..config import resolve_path


class CLSClassifier(nn.Module):
    def __init__(self, encoder: nn.Module | None, hidden_size: int, num_labels: int, dropout: float, init_std: float,
                 head_hidden: int | None = None):
        """encoder=None: the model is the head alone and is fed cached [CLS] vectors (`features=`)."""
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        if head_hidden:  # dropout -> Linear -> GELU -> dropout -> Linear
            self.head = nn.Sequential(nn.Linear(hidden_size, head_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(head_hidden, num_labels))
        else:
            self.head = nn.Linear(hidden_size, num_labels)
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=init_std)
                nn.init.zeros_(m.bias)

    def forward(self, input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None,
                token_type_ids: torch.Tensor | None = None, features: torch.Tensor | None = None) -> torch.Tensor:
        if features is None:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
            features = out.last_hidden_state[:, 0]
        return self.head(self.dropout(features))

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        params = dict(self.named_parameters())
        expected = {n for n, p in params.items() if p.requires_grad}
        missing, unexpected = expected - set(state), set(state) - expected
        if missing or unexpected:
            raise KeyError(f"trainable weights do not match the model: missing={sorted(missing)[:5]} unexpected={sorted(unexpected)[:5]}")
        with torch.no_grad():
            for name, tensor in state.items():
                params[name].copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))


def model_source(model_cfg: dict, model_key: str, local_model_dir: str | None) -> tuple[str, str | None, bool]:
    """(path or hub name, pinned revision, is_local). A snapshot at <local_model_dir>/<key> wins over the Hub."""
    if local_model_dir:
        local = resolve_path(local_model_dir) / model_key
        if local.exists():
            return str(local), model_cfg.get("revision"), True
    return model_cfg["hf_name"], model_cfg.get("revision"), False


def quiet_transformers() -> None:
    """Hide per-load reports and progress bars; unexpected/missing keys are recorded in the run metadata instead."""
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    if hasattr(hf_logging, "disable_progress_bar"):
        hf_logging.disable_progress_bar()


def _vocab_is_uncased(vocab_path: Path) -> bool:
    tokens = [t for t in vocab_path.read_text(encoding="utf-8").splitlines() if not (t.startswith("[") and t.endswith("]"))]
    upper = sum(any(c.isupper() for c in t) for t in tokens)
    return upper < 0.01 * max(1, len(tokens))


def load_tokenizer(model_cfg: dict, source: str, kwargs: dict, is_local: bool) -> tuple[Any, str]:
    """AutoTokenizer, or a BERT WordPiece tokenizer built from vocab.txt when the repo has no tokenizer config.

    yiyanghkust/finbert-pretrain ships only vocab.txt (uncased FinVocab); transformers>=5 cannot build a tokenizer
    from that alone. `do_lower_case` in the model config overrides the casing detected from the vocabulary.
    """
    from transformers import AutoTokenizer, BertTokenizerFast

    try:
        return AutoTokenizer.from_pretrained(source, **kwargs), "AutoTokenizer"
    except (ValueError, OSError):
        if is_local:
            vocab = Path(source) / "vocab.txt"
        else:
            from huggingface_hub import hf_hub_download

            vocab = Path(hf_hub_download(source, "vocab.txt", revision=kwargs.get("revision")))
        lower = model_cfg.get("do_lower_case")
        lower = _vocab_is_uncased(vocab) if lower is None else bool(lower)
        # Positional on purpose: the first parameter is `vocab_file` in transformers 4 and `vocab` in 5
        # (a `vocab_file=` keyword is silently ignored by 5 and yields an empty vocabulary).
        tok = BertTokenizerFast(str(vocab), do_lower_case=lower)
        n_lines = sum(1 for _ in vocab.open(encoding="utf-8"))
        if len(tok) < n_lines:
            raise RuntimeError(f"tokenizer built from {vocab} has {len(tok)} tokens, the file has {n_lines}")
        return tok, f"vocab.txt (do_lower_case={lower})"


PROBE = "Operating profit rose to EUR 13.1 mn from EUR 8.7 mn in the corresponding period in 2007 ."


def check_tokenizer(tokenizer: Any, source: str) -> float:
    """Share of [UNK] in a probe sentence; a broken vocabulary shows up as (nearly) all [UNK]."""
    ids = tokenizer(PROBE, add_special_tokens=False)["input_ids"]
    unk_rate = ids.count(tokenizer.unk_token_id) / max(1, len(ids))
    if unk_rate > 0.2:
        raise RuntimeError(f"{source}: tokenizer maps {unk_rate:.0%} of a plain English sentence to [UNK]")
    return unk_rate


def load_backbone(model_cfg: dict, model_key: str, local_model_dir: str | None = None) -> tuple[Any, nn.Module, dict]:
    """Tokenizer and BERT encoder (no pooler). Raises if any encoder weight is missing from the checkpoint."""
    from transformers import BertModel

    quiet_transformers()
    source, revision, is_local = model_source(model_cfg, model_key, local_model_dir)
    kwargs = {"revision": revision} if revision and not is_local else {}
    tokenizer, tokenizer_source = load_tokenizer(model_cfg, source, kwargs, is_local)
    unk_rate = check_tokenizer(tokenizer, source)
    # BertModel explicitly: the FinBERT config.json has no model_type, so Auto* classes would have to guess.
    encoder, info = BertModel.from_pretrained(source, add_pooling_layer=False, output_loading_info=True, **kwargs)
    missing = sorted(info.get("missing_keys", []))
    if missing:
        raise RuntimeError(f"{source}: encoder weights missing from the checkpoint (would be random): {missing[:10]}")
    cfg = encoder.config
    meta = {
        "source": source,
        "revision": revision,
        "commit_hash": getattr(cfg, "_commit_hash", None) or revision,
        "model_type": cfg.model_type,
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "vocab_size": cfg.vocab_size,
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_source": tokenizer_source,
        "tokenizer_probe_unk_rate": unk_rate,
        "tokenizer_size": len(tokenizer),
        "tokenizer_lowercases": tokenizer.tokenize("Profit ROSE") == tokenizer.tokenize("profit rose"),
        "unexpected_keys_count": len(info.get("unexpected_keys", [])),
        "unexpected_keys_sample": sorted(info.get("unexpected_keys", []))[:10],
    }
    if meta["tokenizer_size"] > meta["vocab_size"]:
        raise RuntimeError(f"{source}: tokenizer has {meta['tokenizer_size']} tokens but the embedding has {meta['vocab_size']}")
    return tokenizer, encoder, meta
