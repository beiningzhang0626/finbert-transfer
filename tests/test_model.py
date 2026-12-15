"""Model tests on a tiny random BERT (no download). Skipped when torch/transformers/peft are missing."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from finsent.modeling.classifier import CLSClassifier  # noqa: E402
from finsent.modeling.strategies import apply_strategy, count_parameters  # noqa: E402


def tiny_model(hidden=32, layers=2):
    cfg = transformers.BertConfig(vocab_size=100, hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=2, intermediate_size=64)
    enc = transformers.BertModel(cfg, add_pooling_layer=False)
    return CLSClassifier(enc, hidden, 3, 0.1, 0.02)


def test_head_only_counts_and_freeze():
    m = tiny_model()
    apply_strategy(m, "head_only", {}, 42)
    assert count_parameters(m)["trainable_params"] == 32 * 3 + 3
    assert not any(p.requires_grad for p in m.encoder.parameters())


def test_lora_counts_match_formula():
    m = tiny_model(hidden=32, layers=2)
    apply_strategy(m, "lora", {"r": 8, "alpha": 16, "dropout": 0.1, "target_modules": ["query", "value"]}, 42)
    expected = 2 * 2 * 8 * (32 + 32) + 32 * 3 + 3
    assert count_parameters(m)["trainable_params"] == expected


def test_tokenizer_from_bare_vocab_file(tmp_path):
    """A repo with only vocab.txt (like yiyanghkust/finbert-pretrain) must give a working, lowercasing tokenizer."""
    from finsent.modeling.classifier import load_tokenizer

    words = ["profit", "rose", "to", "eur", "mn", "from", "."]
    (tmp_path / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]), encoding="utf-8")
    tok, source = load_tokenizer({"do_lower_case": True}, str(tmp_path), {}, is_local=True)
    ids = tok("Profit ROSE to EUR 5 mn .", add_special_tokens=False)["input_ids"]
    assert source.startswith("vocab.txt") and len(tok) == 12
    assert tok.convert_ids_to_tokens(ids) == ["profit", "rose", "to", "eur", "[UNK]", "mn", "."]


def test_bert_base_lora_count_is_297219():
    # bert-base: 12 layers x {query, value} x r(768 + 768) + head 768*3 + 3
    assert 12 * 2 * 8 * (768 + 768) + 768 * 3 + 3 == 297219


def test_trainable_state_roundtrip():
    torch.manual_seed(0)
    m = tiny_model()  # stands in for the pretrained encoder: same seed -> same base weights
    apply_strategy(m, "lora", {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["query", "value"]}, 1)
    with torch.no_grad():  # make the adapters non-trivial (B starts at zero)
        for n, p in m.named_parameters():
            if p.requires_grad:
                p.add_(0.05 * torch.randn_like(p))
    state = m.trainable_state_dict()
    torch.manual_seed(0)
    m2 = tiny_model()
    apply_strategy(m2, "lora", {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["query", "value"]}, 99)
    m2.load_trainable_state_dict(state)
    m.eval(); m2.eval()
    x = torch.randint(0, 100, (2, 7))
    assert torch.allclose(m(x), m2(x), atol=1e-6)


def test_mlp_head_and_cached_features():
    m = CLSClassifier(None, 768, 3, 0.1, 0.02, head_hidden=256)
    apply_strategy(m, "head_only_mlp", {"kind": "head_only"}, 42)
    assert count_parameters(m)["trainable_params"] == 768 * 256 + 256 + 256 * 3 + 3 == 197635
    assert m.eval()(features=torch.randn(5, 768)).shape == (5, 3)
    torch.manual_seed(0)
    full = tiny_model()
    torch.manual_seed(0)
    assert torch.equal(CLSClassifier(None, 32, 3, 0.1, 0.02).head.weight, tiny_model().head.weight) is False  # encoder init uses the RNG first
    x = torch.randint(0, 100, (2, 7))
    full.eval()
    cls = full.encoder(input_ids=x).last_hidden_state[:, 0]
    assert torch.allclose(full(x), full(features=cls))  # a head fed the cached [CLS] vector equals the full model


def test_cached_head_training_end_to_end(tmp_path):
    """train_run + prediction on a fake feature store: linearly separable 8-d features."""
    import numpy as np
    import pandas as pd

    from finsent.evaluation.predict import load_run_head, predict_frame_cached
    from finsent.training.trainer import train_run

    rng = np.random.default_rng(0)
    n = 240
    y = np.arange(n) % 3
    feats = (np.eye(3)[y] @ rng.normal(size=(3, 8)) * 3 + rng.normal(size=(n, 8)) * 0.3).astype(np.float32)
    ids = [f"pb_{i:05d}" for i in range(n)]
    manifest = pd.DataFrame({"sample_id": ids, "source": "phrasebank", "split": ["train"] * 180 + ["val"] * 60, "label_id": y,
                             "label": np.array(["negative", "neutral", "positive"])[y], "text": "x"})

    class Store:
        def get(self, key):
            return {"meta": {"hidden_size": 8, "encoder_params": 1000, "source": "fake", "revision": "r", "commit_hash": "r", "tokenizer_lowercases": True}}

        def lookup(self, key, sample_ids):
            rows = [ids.index(s) for s in sample_ids]
            return torch.from_numpy(feats[rows]), np.full(len(rows), 9), np.zeros(len(rows), dtype=bool)

    training = {"batch_size": 16, "eval_batch_size": 64, "max_length": 128, "max_epochs": 1, "min_steps": 60, "weight_decay": 0.01,
                "warmup_ratio": 0.1, "grad_clip": 1.0, "head_dropout": 0.1, "head_init_std": 0.02, "deterministic": True}
    for name, scfg in (("head_only", {"kind": "head_only", "cached_features": True, "max_epochs": 2}),
                       ("head_only_mlp", {"kind": "head_only", "cached_features": True, "max_epochs": 2, "head": {"hidden": 16}})):
        rc = {"run_id": name, "model_key": "bert", "model": {}, "fraction": 1.0, "strategy": name, "strategy_config": scfg, "seed": 42,
              "lr": 3e-2, "training": training, "data_version": "v"}
        result = train_run(rc, manifest, tmp_path / name, echo=None, features=Store())
        assert result["status"] == "completed" and result["n_epochs"] == 5 and result["n_steps"] == 60  # 12 steps/epoch, floor 60
        assert result["val_macro_f1"] > 0.95 and result["device"] == "cpu"
        assert result["total_params"] == result["trainable_params"] + 1000
        head, best_epoch = load_run_head(tmp_path / name, 8)
        frame = predict_frame_cached(head, Store(), "bert", manifest[manifest["split"] == "val"])
        assert best_epoch == result["best_epoch"] and {"logit_negative", "p_neutral", "n_tokens", "truncated"} <= set(frame.columns)
        assert (frame["pred"].to_numpy() == manifest[manifest["split"] == "val"]["label"].to_numpy()).mean() > 0.95
