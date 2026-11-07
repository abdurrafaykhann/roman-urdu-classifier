"""Inter-annotator agreement (Cohen's kappa) between two annotators on the same messages."""
from __future__ import annotations

from collections import Counter


def cohen_kappa(a: list[str], b: list[str]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("need two equally long, non-empty label lists")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    if pe == 1:
        return 1.0
    return (po - pe) / (1 - pe)


def agreement_report(labels_a: dict[str, dict], labels_b: dict[str, dict], fields=("intent", "mood", "lang")) -> dict:
    """labels_*: message id -> {"intent":..., "mood":..., "lang":...}. Uses ids both annotators labeled."""
    ids = sorted(set(labels_a) & set(labels_b))
    rep: dict = {"n": len(ids)}
    for f in fields:
        if ids:
            x, y = [labels_a[i][f] for i in ids], [labels_b[i][f] for i in ids]
            rep[f] = {
                "kappa": round(cohen_kappa(x, y), 3),
                "raw_agreement": round(sum(p == q for p, q in zip(x, y, strict=True)) / len(ids), 3),
            }
    return rep
