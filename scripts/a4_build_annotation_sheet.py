"""A4 manual error analysis: build the blinded annotation items and the key.

Reads the four error samples in reports/round2/errors/ (written by finsent.analysis.errors,
source condition head_only / 100% / seed 42) and writes, to reports/round2/errors/annotation/:

- annotation_items.csv  what annotators see: item_id, dataset, text_type, text, fiqa_target,
                        fiqa_score, gold, prediction. No model name, no probabilities.
- annotation_key.csv    item_id -> sample_id and which model's sample(s) the row came from.
                        Annotators must not open this file.

A text that is in both models' samples with the same wrong prediction becomes one item, and its
label later counts for both models. Items are grouped by dataset (PhraseBank first, then FiQA) and
shuffled within each group with a fixed seed. The input CSVs are not modified.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ERR = ROOT / "reports" / "round2" / "errors"
OUT = ERR / "annotation"
SEED = 2026

SAMPLES = {
    ("phrasebank", "bert"): "errors_bert_pb_test.csv",
    ("phrasebank", "finbert"): "errors_finbert_pb_test.csv",
    ("fiqa", "bert"): "errors_bert_fiqa.csv",
    ("fiqa", "finbert"): "errors_finbert_fiqa.csv",
}


def main() -> None:
    manifest = pd.read_csv(ROOT / "data" / "processed" / "data_manifest.csv", encoding="utf-8-sig")
    manifest = manifest.set_index("sample_id")

    rows = []
    for (dataset, model), fname in SAMPLES.items():
        df = pd.read_csv(ERR / fname)
        for r in df.itertuples(index=False):
            rows.append({"dataset": dataset, "model": model, "sample_id": r.sample_id,
                         "text": r.text, "text_type": r.text_type, "gold": r.gold, "prediction": r.pred})
    long = pd.DataFrame(rows)
    assert len(long) == 200

    grouped = (long.groupby(["dataset", "sample_id", "gold", "prediction"], sort=True)
               .agg(text=("text", "first"), text_type=("text_type", "first"),
                    models=("model", lambda s: "+".join(sorted(s))))
               .reset_index())

    rng = np.random.default_rng(SEED)
    parts = []
    for dataset, prefix in [("phrasebank", "P"), ("fiqa", "F")]:
        g = grouped[grouped.dataset == dataset].reset_index(drop=True)
        g = g.iloc[rng.permutation(len(g))].reset_index(drop=True)
        g["item_id"] = [f"{prefix}{i + 1:03d}" for i in range(len(g))]
        parts.append(g)
    items = pd.concat(parts, ignore_index=True)

    is_fiqa = items.dataset == "fiqa"
    items["fiqa_target"] = ""
    items["fiqa_score"] = np.nan
    items.loc[is_fiqa, "fiqa_target"] = items.loc[is_fiqa, "sample_id"].map(manifest["targets"])
    items.loc[is_fiqa, "fiqa_score"] = items.loc[is_fiqa, "sample_id"].map(manifest["mean_score"])
    items["dataset"] = items.dataset.map({"phrasebank": "PhraseBank", "fiqa": "FiQA"})

    OUT.mkdir(parents=True, exist_ok=True)
    items[["item_id", "dataset", "text_type", "text", "fiqa_target", "fiqa_score", "gold", "prediction"]] \
        .to_csv(OUT / "annotation_items.csv", index=False, encoding="utf-8")
    key = items[["item_id", "dataset", "sample_id", "gold", "prediction", "models"]].copy()
    key["in_bert_sample"] = key.models.str.contains("bert") & ~key.models.eq("finbert")
    key["in_finbert_sample"] = key.models.str.contains("finbert")
    key.drop(columns="models").to_csv(OUT / "annotation_key.csv", index=False, encoding="utf-8")

    n_b = int(key.in_bert_sample.sum())
    n_f = int(key.in_finbert_sample.sum())
    print(f"items: {len(items)} (PhraseBank {int((~is_fiqa).sum())}, FiQA {int(is_fiqa.sum())}); "
          f"covers BERT rows {n_b}, FinBERT rows {n_f}; shared {n_b + n_f - len(items)}")
    assert n_b == 100 and n_f == 100


if __name__ == "__main__":
    main()
