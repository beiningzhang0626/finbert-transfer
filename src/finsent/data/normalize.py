"""Text normalization used for duplicate matching (never for model input)."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Callable

_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str, unicode_form: str | None = "NFKC", casefold: bool = True, collapse_whitespace: bool = True) -> str:
    s = unicodedata.normalize(unicode_form, text) if unicode_form else text
    if casefold:
        s = s.casefold()
    if collapse_whitespace:
        s = _WHITESPACE.sub(" ", s).strip()
    return s


def make_normalizer(cfg: dict) -> Callable[[str], str]:
    """Build a normalizer from the `normalization` block of configs/data.yaml."""
    form = cfg.get("unicode_form", "NFKC")
    casefold = bool(cfg.get("casefold", True))
    collapse = bool(cfg.get("collapse_whitespace", True))
    return lambda s: normalize_text(s, form, casefold, collapse)


def text_hash(normalized: str) -> str:
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12]
