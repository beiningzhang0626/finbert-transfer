"""Check that this machine can run the project.

  python scripts/check_env.py               # packages, GPU, data, and both pinned models (downloaded on first use)
  python scripts/check_env.py --no-models   # skip model loading
  python scripts/check_env.py --benchmark   # also time training steps on real data and estimate run times
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # make `finsent` importable without installing
from finsent.utils.io import configure_stdout  # noqa: E402

configure_stdout()

from finsent.config import PROJECT_ROOT, RunSpec, load_yaml, resolve_path, run_config  # noqa: E402
from finsent.utils.provenance import package_versions  # noqa: E402

REQUIRED = ("numpy", "pandas", "scikit-learn", "rapidfuzz", "pyyaml", "torch", "transformers", "peft")
BERT_BASE_EXPECTED = {"head_only": 2307, "lora": 297219}


def check_packages() -> bool:
    versions = package_versions()
    print(f"python {sys.version.split()[0]} ({sys.executable})")
    ok = True
    for name, v in versions.items():
        print(f"  {name:16s} {v or 'MISSING'}")
        ok &= bool(v) or name not in REQUIRED
    return ok


def check_device() -> None:
    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}, {props.total_memory / 2**30:.1f} GiB, torch CUDA {torch.version.cuda}")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        print("GPU: Apple MPS (used automatically; not tested in this project)")
    else:
        print("GPU: none (training will run on CPU, which is much slower)")


def check_data(data_cfg_path: str) -> None:
    from finsent.data.load_raw import verify_sources
    from finsent.utils.io import read_json

    cfg = load_yaml(data_cfg_path)
    try:
        verify_sources(cfg["sources"])
        print("raw data: present, checksums match")
    except (FileNotFoundError, ValueError) as e:
        print(f"raw data: PROBLEM - {e}")
    hashes = resolve_path(cfg["outputs"]["processed_dir"]) / "split_hashes.json"
    if hashes.exists():
        print(f"processed data: data_version {read_json(hashes)['data_version']}")
    else:
        print("processed data: not finalized yet (run scripts/prepare_data.py --stage finalize)")


def check_models(cfg: dict) -> None:
    import torch

    from finsent.modeling.strategies import build_model

    for key in cfg["models"]:
        for strategy in cfg["strategies"]:
            spec = RunSpec(key, 1.0, strategy, 42, float(cfg["strategies"][strategy]["learning_rates"][0]))
            model, tok, meta = build_model(run_config(cfg, spec, "check"))
            expected = BERT_BASE_EXPECTED.get(strategy) if (meta["hidden_size"], meta["num_hidden_layers"]) == (768, 12) else None
            flag = "" if expected in (None, meta["trainable_params"]) else f"  <-- expected {expected}"
            print(f"  {key:8s} {strategy:9s} trainable={meta['trainable_params']:>8,} total={meta['total_params']:>12,} "
                  f"vocab={meta['vocab_size']} tokenizer={meta['tokenizer_class']} lowercases={meta['tokenizer_lowercases']} "
                  f"ignored_checkpoint_keys={meta['unexpected_keys_count']}{flag}")
            del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def benchmark(cfg: dict, manifest_path: str, steps: int) -> None:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from finsent.modeling.strategies import build_model
    from finsent.training.dataset import build_dataset, load_manifest, make_collate, select_eval, select_train
    from finsent.training.trainer import resolve_device

    manifest, _ = load_manifest(resolve_path(manifest_path))
    device = resolve_device(cfg["training"].get("device", "auto"))
    t = cfg["training"]
    n_train = {f: len(select_train(manifest, f)) for f in cfg["fractions"]}
    n_eval = len(select_eval(manifest, "pb_val"))
    per_strategy = {}
    for strategy in cfg["strategies"]:
        times = []
        for key in cfg["models"]:
            spec = RunSpec(key, 1.0, strategy, 42, float(cfg["strategies"][strategy]["learning_rates"][0]))
            model, tok, _ = build_model(run_config(cfg, spec, "bench"))
            model.to(device).train()
            ds, _ = build_dataset(select_train(manifest, 1.0).head(int(t["batch_size"]) * (steps + 3)), tok, int(t["max_length"]))
            loader = DataLoader(ds, batch_size=int(t["batch_size"]), shuffle=False, collate_fn=make_collate(tok.pad_token_id))
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
            for i, batch in enumerate(loader):
                if i == 3:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.time()
                labels = batch.pop("labels").to(device)
                loss = F.cross_entropy(model(**{k: v.to(device) for k, v in batch.items()}), labels)
                opt.zero_grad()
                loss.backward()
                opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() / 2**30
                torch.cuda.reset_peak_memory_stats()
            else:
                peak = float("nan")
            per_step = (time.time() - t0) / steps
            times.append(per_step)
            print(f"  {key:8s} {strategy:9s} {per_step * 1000:7.1f} ms/step  peak GPU memory {peak:.2f} GiB")
            del model, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()
        per_strategy[strategy] = sum(times) / len(times)
    print(f"estimated training time per run ({t['max_epochs']} epochs incl. validation, rough):")
    total = 0.0
    for strategy, per_step in per_strategy.items():
        for f, n in n_train.items():
            steps_run = int(t["max_epochs"]) * math.ceil(n / int(t["batch_size"]))
            minutes = steps_run * per_step * 1.25 / 60 + int(t["max_epochs"]) * n_eval / 2000
            runs = len(cfg["models"]) * len(cfg["seeds"]) * len(cfg["strategies"][strategy]["learning_rates"])
            total += minutes * runs
            print(f"  {strategy:9s} {round(f * 100):3d}% data: ~{minutes:.1f} min per run x {runs} runs")
    print(f"  whole grid with seeds {cfg['seeds']}: ~{total:.0f} min")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--no-models", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--manifest", help="manifest for --benchmark (default: data.manifest from the config)")
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()

    print(f"project: {PROJECT_ROOT}")
    if not check_packages():
        raise SystemExit("missing packages: run the setup script (see README)")
    check_device()
    check_data(args.data_config)
    cfg = load_yaml(args.config)
    if not args.no_models:
        print("models (first run downloads ~0.9 GB from the Hugging Face Hub):")
        check_models(cfg)
    if args.benchmark:
        print(f"benchmark ({args.steps} training steps per model and strategy):")
        benchmark(cfg, args.manifest or cfg["data"]["manifest"], args.steps)
    print("OK")


if __name__ == "__main__":
    main()
