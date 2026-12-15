"""Download the raw datasets listed under `sources` in configs/data.yaml and verify their SHA256.

Existing files are kept if their checksum matches. Each dataset lives in its own folder under data/raw/.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # make `finsent` importable without installing
from finsent.utils.io import configure_stdout  # noqa: E402

configure_stdout()

from finsent.config import load_yaml, resolve_path
from finsent.data.load_raw import sha256_file


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "finsent-data-download"})
    with urllib.request.urlopen(req, timeout=60) as resp, tempfile.NamedTemporaryFile(delete=False, dir=dest.parent, suffix=".part") as tmp:
        shutil.copyfileobj(resp, tmp)
    Path(tmp.name).replace(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    failed = False
    for name, src in cfg["sources"].items():
        dest = resolve_path(src["dest"])
        if not dest.exists():
            print(f"{name}: downloading {src['url']}")
            download(src["url"], dest)
        digest = sha256_file(dest)
        expected = src.get("sha256")
        if expected and digest != expected:
            failed = True
            print(f"{name}: CHECKSUM MISMATCH {dest}\n  got      {digest}\n  expected {expected}")
        else:
            print(f"{name}: ok {dest.relative_to(resolve_path('.'))} sha256={digest}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
