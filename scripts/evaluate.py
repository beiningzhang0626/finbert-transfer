"""Score every selected checkpoint on PhraseBank validation and test and all retained FiQA texts -> outputs/predictions.csv.

Subgroups (headline / post / one-annotation / multi-target) are flags on the same predictions. PhraseBank
validation predictions (eval_set "pb_val") are not used by summarize.py; they are stored so that follow-up
analyses (e.g. probability calibration before prior correction, NEXT_STEPS.md) need no GPU.
A run is skipped when predictions.csv already has every eval set for it, unless --force.
"""

from __future__ import annotations

import argparse

import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # make `finsent` importable without installing
from finsent.utils.io import configure_stdout  # noqa: E402

configure_stdout()

from finsent.config import load_yaml, resolve_path
from finsent.training.dataset import load_data, select_eval
from finsent.training.runner import run_dir_for
from finsent.utils.io import read_csv, read_json, write_csv

FLAGS = ["text_type", "is_primary", "is_one_annotation", "is_multi_target_agree"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", help="override training.device")
    args = ap.parse_args()

    import torch

    from finsent.evaluation.predict import load_run_head, load_run_model, predict_frame, predict_frame_cached
    from finsent.training.features import FeatureStore
    from finsent.training.trainer import resolve_device

    cfg = load_yaml(args.config)
    out_dir = resolve_path(cfg["output_dir"])
    selected = read_csv(out_dir / "selected.csv", dtype={"data_version": str, "run_id": str})
    manifest, data_version, _ = load_data(cfg)
    pred_path = out_dir / "predictions.csv"
    names = ("pb_val", "pb_test", "fiqa")
    existing = read_csv(pred_path, dtype={"sample_id": str}) if pred_path.exists() and not args.force else pd.DataFrame()
    done: set[str] = set()
    if len(existing):
        have = existing.groupby("run_id")["eval_set"].agg(set)
        done = {rid for rid, sets in have.items() if set(names) <= sets}
        existing = existing[existing["run_id"].isin(done)]  # runs missing an eval set are scored again in full
    device = resolve_device(args.device or cfg["training"].get("device", "auto"))
    tcfg = cfg["training"]
    eval_sets = {name: select_eval(manifest, name) for name in names}
    features = FeatureStore(cfg, manifest, data_version, args.device)

    new = []
    for r in selected.itertuples():
        if r.run_id in done:
            continue
        if r.data_version != data_version:
            raise SystemExit(f"{r.run_id} was trained on data_version {r.data_version}, manifest is {data_version}")
        run_dir = run_dir_for(cfg, r.run_id)
        cached = bool(read_json(run_dir / "config.json")["run_config"]["strategy_config"].get("cached_features"))
        if cached:
            model, best_epoch = load_run_head(run_dir, int(features.get(r.model)["meta"]["hidden_size"]))
        else:
            model, tokenizer, info = load_run_model(run_dir, device)
            best_epoch = info["best_epoch"]
        for name, df in eval_sets.items():
            if cached:
                p = predict_frame_cached(model, features, r.model, df)
            else:
                p = predict_frame(model, tokenizer, df, int(tcfg["max_length"]), int(tcfg["eval_batch_size"]), device, bool(tcfg.get("fp16", False)))
            p.insert(0, "eval_set", name)
            for col, val in (("run_id", r.run_id), ("model", r.model), ("fraction", r.fraction), ("strategy", r.strategy), ("seed", r.seed)):
                p.insert(0, col, val)
            p = p.merge(df[["sample_id", "label", *FLAGS]].rename(columns={"label": "gold"}), on="sample_id", how="left")
            new.append(p)
        print(f"evaluated {r.run_id} (best epoch {best_epoch})")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cols = ["run_id", "model", "fraction", "strategy", "seed", "sample_id", "eval_set", *FLAGS, "gold", "pred",
            "p_negative", "p_neutral", "p_positive", "logit_negative", "logit_neutral", "logit_positive", "n_tokens", "truncated"]
    frames = [f for f in [existing, *new] if len(f)]
    if not frames:
        print("nothing to evaluate")
        return
    allp = pd.concat(frames, ignore_index=True).reindex(columns=cols)  # rows scored before logits were stored keep them empty
    allp = allp[allp["run_id"].isin(selected["run_id"])]  # drop runs no longer selected
    write_csv(allp, pred_path)
    print(f"{len(allp)} prediction rows for {allp['run_id'].nunique()} runs -> {pred_path}")


if __name__ == "__main__":
    main()
