"""Tokenization by text type for each model's tokenizer (NEXT_STEPS.md, A6) -> outputs/tokenization_stats.csv.

  python scripts/tokenization_stats.py

Words are whitespace-separated. Per tokenizer and text type (PhraseBank news, FiQA headlines, FiQA posts):
share of words split into two or more word pieces, share of word pieces that are [UNK], mean tokens per text
(with [CLS] and [SEP]), share of texts longer than max_length. Descriptive only; needs no GPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # make `finsent` importable without installing
from finsent.config import load_yaml, resolve_path  # noqa: E402
from finsent.modeling.classifier import load_tokenizer, model_source  # noqa: E402
from finsent.training.dataset import load_manifest  # noqa: E402
from finsent.utils.io import write_csv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    manifest, _ = load_manifest(resolve_path(cfg["data"]["manifest"]))
    max_length = int(cfg["training"]["max_length"])
    rows = []
    for key, mcfg in cfg["models"].items():
        source, revision, is_local = model_source(mcfg, key, cfg.get("local_model_dir") or "models")
        tok, _ = load_tokenizer(mcfg, source, {"revision": revision} if revision and not is_local else {}, is_local)
        for text_type, part in manifest.groupby("text_type", sort=True):
            words = [w for text in part["text"] for w in text.split()]
            pieces = tok(words, add_special_tokens=False)["input_ids"]
            n_pieces = sum(len(p) for p in pieces)
            lengths = [len(ids) for ids in tok(part["text"].tolist(), truncation=False)["input_ids"]]
            rows.append({"model": key, "text_type": text_type, "n_texts": len(part), "n_words": len(words),
                         "split_word_share": sum(len(p) > 1 for p in pieces) / len(words),
                         "unk_piece_share": sum(p.count(tok.unk_token_id) for p in pieces) / n_pieces,
                         "pieces_per_word": n_pieces / len(words), "mean_tokens": sum(lengths) / len(lengths),
                         "truncated_share": sum(n > max_length for n in lengths) / len(lengths)})
    out = pd.DataFrame(rows)
    path = resolve_path(cfg["output_dir"]) / "tokenization_stats.csv"
    write_csv(out, path)
    print(out.round(4).to_string(index=False))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
