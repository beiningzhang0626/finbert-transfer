"""Duplicate detection: union-find grouping, near-duplicate candidate pairs, review hints."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Hashable, Iterable, Sequence

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein


class UnionFind:
    def __init__(self, items: Iterable[Hashable]):
        self.parent = {x: x for x in items}

    def find(self, x: Hashable) -> Hashable:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: Hashable, b: Hashable) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def components(self) -> list[list[Hashable]]:
        groups: dict[Hashable, list] = {}
        for x in self.parent:  # dict order = insertion order, so output is deterministic
            groups.setdefault(self.find(x), []).append(x)
        return list(groups.values())


def similarity(a: str, b: str) -> float:
    """Normalized Levenshtein similarity: 1 - distance / max(len(a), len(b))."""
    return Levenshtein.normalized_similarity(a, b)


def meets_threshold(a: str, b: str, threshold: float) -> bool:
    """Exact (rational) check of similarity >= threshold, free of float rounding at the boundary."""
    length = max(len(a), len(b))
    if length == 0:
        return True
    distance = Levenshtein.distance(a, b)
    return Fraction(length - distance, length) >= Fraction(str(threshold))


def near_dup_pairs(texts_a: Sequence[str], texts_b: Sequence[str] | None = None, threshold: float = 0.9, workers: int = -1) -> list[tuple[int, int, float]]:
    """Index pairs (i, j, similarity) with similarity >= threshold and non-identical texts.

    texts_b=None compares texts_a with itself (i < j). Inputs should already be normalized.
    """
    same = texts_b is None
    choices = texts_a if same else texts_b
    if len(texts_a) == 0 or len(choices) == 0:
        return []
    # A slightly lower cutoff catches float32 boundary cases; meets_threshold() then decides exactly.
    matrix = process.cdist(
        list(texts_a), list(choices), scorer=Levenshtein.normalized_similarity,
        score_cutoff=max(threshold - 1e-4, 0.0), dtype=np.float32, workers=workers,
    )
    if same:
        matrix = np.triu(matrix, k=1)
    pairs = []
    for i, j in zip(*np.nonzero(matrix)):
        a, b = texts_a[i], choices[j]
        if a == b:
            continue  # exact matches are handled by exact grouping
        if meets_threshold(a, b, threshold):
            pairs.append((int(i), int(j), similarity(a, b)))
    pairs.sort()
    return pairs


_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_TOKEN = re.compile(r"\w+(?:'\w+)?|[^\w\s]")
_NEGATIONS = {"not", "no", "never", "nor", "none", "nothing", "without", "cannot", "neither"}


def _negation_markers(tokens: list[str]) -> set[str]:
    return {t for t in tokens if t in _NEGATIONS or t.endswith("n't")}


def diff_hints(a: str, b: str) -> dict[str, object]:
    """Cheap hints for the human reviewer. They never decide anything on their own."""
    ta, tb = _TOKEN.findall(a), _TOKEN.findall(b)
    sa, sb = set(ta), set(tb)
    return {
        "numbers_differ": sorted(set(_NUMBER.findall(a))) != sorted(set(_NUMBER.findall(b))),
        "negation_differs": _negation_markers(ta) != _negation_markers(tb),
        "only_in_a": " ".join(sorted(sa - sb)),
        "only_in_b": " ".join(sorted(sb - sa)),
    }
