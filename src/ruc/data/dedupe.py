"""Exact and near-duplicate detection. Pure numpy/python MinHash + LSH banding over character 4-grams."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict

import numpy as np

from ..normalize import normalize

_PUNCT = re.compile(r"[^\w\s]", re.U)


def canonical(text: str) -> str:
    """Form used for duplicate checks: normalizer applied, punctuation and emoji gone, spaces collapsed."""
    return " ".join(_PUNCT.sub(" ", normalize(text)).split())


def shingles(text: str, k: int = 4) -> set[str]:
    t = f" {canonical(text)} "
    if len(t) <= k:
        return {t}
    return {t[i : i + k] for i in range(len(t) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


_PRIME = (1 << 31) - 1


def _hash(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") & 0x7FFFFFFF


class MinHasher:
    def __init__(self, num_perm: int = 64, seed: int = 1):
        rng = np.random.RandomState(seed)
        self.a = rng.randint(1, _PRIME, size=num_perm).astype(np.int64)
        self.b = rng.randint(0, _PRIME, size=num_perm).astype(np.int64)
        self.num_perm = num_perm

    def signature(self, sh: set[str]) -> tuple[int, ...]:
        h = np.array([_hash(s) for s in sh] or [0], dtype=np.int64)
        return tuple(((self.a[:, None] * h[None, :] + self.b[:, None]) % _PRIME).min(axis=1).tolist())


def near_duplicate_pairs(texts: list[str], threshold: float = 0.8, num_perm: int = 64, bands: int = 16) -> list[tuple[int, int, float]]:
    """Return (i, j, jaccard) for pairs above the threshold. LSH proposes candidates, exact Jaccard confirms."""
    mh = MinHasher(num_perm)
    sets = [shingles(t) for t in texts]
    rows = num_perm // bands
    buckets: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(sets):
        sig = mh.signature(s)
        for b in range(bands):
            buckets[(b, sig[b * rows : (b + 1) * rows])].append(i)
    seen: set[tuple[int, int]] = set()
    out = []
    for members in buckets.values():
        if len(members) < 2:
            continue
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                i, j = members[x], members[y]
                if (i, j) in seen:
                    continue
                seen.add((i, j))
                jac = jaccard(sets[i], sets[j])
                if jac >= threshold:
                    out.append((i, j, jac))
    return out


def dedupe(rows: list[dict], threshold: float = 0.8, text_key: str = "text") -> tuple[list[dict], dict]:
    """Drop exact duplicates (after canonicalization), then near duplicates (keep the first). Returns (kept, report)."""
    seen: set[str] = set()
    exact_kept = []
    for r in rows:
        c = canonical(r[text_key])
        if not c or c in seen:
            continue
        seen.add(c)
        exact_kept.append(r)
    pairs = near_duplicate_pairs([r[text_key] for r in exact_kept], threshold)
    drop: set[int] = set()
    for i, j, _ in sorted(pairs):
        if i not in drop:
            drop.add(j)
    kept = [r for k, r in enumerate(exact_kept) if k not in drop]
    return kept, {"input": len(rows), "exact_removed": len(rows) - len(exact_kept), "near_removed": len(drop), "kept": len(kept),
                  "threshold": threshold}


def drop_matches_of(rows: list[dict], reference: list[dict], threshold: float = 0.8, text_key: str = "text") -> tuple[list[dict], int]:
    """Remove rows that duplicate (exactly or nearly) any reference row, e.g. training rows that resemble the human test set."""
    if not rows or not reference:
        return rows, 0
    texts = [r[text_key] for r in rows] + [r[text_key] for r in reference]
    n = len(rows)
    ref_canon = {canonical(r[text_key]) for r in reference}
    drop = {i for i, r in enumerate(rows) if canonical(r[text_key]) in ref_canon}
    for x, y, _ in near_duplicate_pairs(texts, threshold):
        if (x < n) != (y < n):
            drop.add(x if x < n else y)
    return [r for i, r in enumerate(rows) if i not in drop], len(drop)
