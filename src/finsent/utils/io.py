"""File I/O helpers. CSVs are UTF-8 with BOM so Excel opens them correctly."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

CSV_ENCODING = "utf-8-sig"
FALLBACK_ENCODINGS = ("utf-8-sig", "gb18030")  # Excel on a Chinese locale may re-save as GBK


def configure_stdout() -> None:
    """Avoid UnicodeEncodeError on consoles with a legacy code page."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _atomic_write(path: Path, write_fn) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        write_fn(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    _atomic_write(Path(path), lambda tmp: df.to_csv(tmp, index=False, encoding=CSV_ENCODING))


def read_csv(path: str | Path, text: bool = False, **kwargs) -> pd.DataFrame:
    """Read a CSV written by write_csv (or re-saved by Excel).

    text=True keeps every column as a string and empty cells as "" (used for review files).
    """
    if text:
        kwargs.setdefault("dtype", str)
        kwargs.setdefault("keep_default_na", False)
    last_error: Exception | None = None
    for enc in FALLBACK_ENCODINGS:
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError as e:
            last_error = e
    raise last_error  # type: ignore[misc]


def write_json(obj: Any, path: str | Path) -> None:
    def _write(tmp: str) -> None:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=False, default=str)
            f.write("\n")

    _atomic_write(Path(path), _write)


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_text(text: str, path: str | Path) -> None:
    def _write(tmp: str) -> None:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)

    _atomic_write(Path(path), _write)


def as_bool(series: pd.Series) -> pd.Series:
    """Parse booleans that went through CSV (True/False/'True'/1/'' -> bool, missing -> False)."""
    mapping = {"true": True, "1": True, "1.0": True, "false": False, "0": False, "0.0": False, "": False, "nan": False}
    return series.map(lambda v: v if isinstance(v, bool) else mapping.get(str(v).strip().lower(), False)).astype(bool)
