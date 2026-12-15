"""Download pinned model snapshots to models/<key>/ (for machines without Hub access at training time).

Afterwards set `local_model_dir: models` in configs/experiment.yaml.
"""

from __future__ import annotations

import argparse

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # make `finsent` importable without installing
from finsent.utils.io import configure_stdout  # noqa: E402

configure_stdout()

from finsent.config import load_yaml, resolve_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--out", default="models")
    args = ap.parse_args()
    from huggingface_hub import snapshot_download

    cfg = load_yaml(args.config)
    for key, m in cfg["models"].items():
        dest = resolve_path(args.out) / key
        path = snapshot_download(m["hf_name"], revision=m.get("revision"), local_dir=dest,
                                 allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin"],
                                 ignore_patterns=["*onnx*", "*.msgpack", "*.h5", "*.ot", "coreml/*"])
        print(f"{key}: {m['hf_name']}@{m.get('revision')} -> {path}")


if __name__ == "__main__":
    main()
