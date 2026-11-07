"""Mine candidate spelling variants from raw text, for a human to review before adding to normalize.VARIANT_GROUPS.

A token is a candidate variant of canonical word C when it is frequent enough and either has the same consonant skeleton
as C (dropped vowels: "mjhe" ~ "mujhe") or is within edit distance 1 of C (and is not itself a known word).
Output is a ranked list, never applied automatically.
"""
from __future__ import annotations

import re
from collections import Counter

from ..normalize import VARIANT2CANON, VARIANT_GROUPS

_TOKEN = re.compile(r"[a-z]+")


def skeleton(w: str) -> str:
    s = w[0] + re.sub(r"[aeiouy]", "", w[1:])
    return re.sub(r"(.)\1+", r"\1", s)


def edit_distance_le1(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    i = 0
    while i < len(short) and short[i] == long_[i]:
        i += 1
    return short[i:] == long_[i + 1 :]


def mine_variants(texts: list[str], min_count: int = 5, min_len: int = 3) -> list[dict]:
    counts: Counter[str] = Counter()
    for t in texts:
        counts.update(_TOKEN.findall(t.lower()))
    known = set(VARIANT_GROUPS) | set(VARIANT2CANON)
    skel: dict[str, list[str]] = {}
    for c in VARIANT_GROUPS:
        if len(c) >= min_len:
            skel.setdefault(skeleton(c), []).append(c)
    out = []
    for tok, n in counts.items():
        if n < min_count or tok in known or len(tok) < min_len:
            continue
        hits = set(skel.get(skeleton(tok), []))
        hits |= {c for c in VARIANT_GROUPS if len(c) >= 4 and edit_distance_le1(tok, c)}
        # Skeleton collisions between very short skeletons ("kr", "hn") are too ambiguous to suggest.
        hits = {c for c in hits if len(skeleton(c)) >= 3 or edit_distance_le1(tok, c)}
        if len(hits) == 1:
            out.append({"variant": tok, "canonical": next(iter(hits)), "count": n})
    return sorted(out, key=lambda r: -r["count"])
