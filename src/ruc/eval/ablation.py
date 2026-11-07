"""Augmentation / normalizer ablation helpers. One rule decides "helped": the mean gain over the base setting must be
positive, larger than twice the seed-to-seed standard deviation of the gain, and at least 0.02 macro-F1. Anything else is reported as "no clear effect"."""
from __future__ import annotations

import numpy as np

from ..augment import augment

SETTINGS: dict[str, list[str]] = {
    "base": [],
    "spelling": ["spelling"],
    "vowels": ["vowels"],
    "typos": ["typos"],
    "codeswitch": ["codeswitch"],
    "emoji": ["emoji"],
    "all": ["spelling", "vowels", "typos", "codeswitch", "emoji"],
}


def augment_rows(rows: list[dict], ops: list[str], seed: int, copies: int = 1) -> list[dict]:
    """Original rows plus `copies` augmented copies of each (same labels). No-op when ops is empty."""
    if not ops:
        return list(rows)
    out = list(rows)
    for c in range(copies):
        for i, r in enumerate(rows):
            t = augment(r["text"], seed * 1_000_003 + c * 7919 + i, ops, r.get("mood"))
            if t != r["text"]:
                out.append({**r, "text": t, "augmented": True})
    return out


MIN_EFFECT = 0.02  # a gain smaller than this is inside the noise of a ~300-message test set, whatever the seed spread says


def verdict(gains: list[float]) -> str:
    g = np.array(gains, dtype=float)
    if len(g) < 2:
        return "not enough seeds"
    mean, std = float(g.mean()), float(g.std(ddof=1))
    if mean > 0 and mean > 2 * std and mean >= MIN_EFFECT:
        return "helped"
    if mean < 0 and -mean > 2 * std and -mean >= MIN_EFFECT:
        return "hurt"
    return "no clear effect"


def summarize(scores: dict[str, list[float]], base: str = "base") -> list[dict]:
    """scores: setting -> metric per seed (same seed order across settings). Returns rows with mean, std, gain vs base, verdict."""
    b = np.array(scores[base], dtype=float)
    rows = []
    for name, vals in scores.items():
        v = np.array(vals, dtype=float)
        gain = (v - b).tolist()
        rows.append({"setting": name, "mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                     "gain_mean": float(np.mean(gain)), "gain_std": float(np.std(gain, ddof=1)) if len(gain) > 1 else 0.0,
                     "verdict": "reference" if name == base else verdict(gain)})
    return rows


def to_markdown(title: str, summ: dict[str, list[dict]]) -> str:
    """summ: metric name -> summarize() rows."""
    out = [f"### {title}", ""]
    for metric, rows in summ.items():
        out += [f"**{metric}**", "", "| Setting | mean ± std | gain vs base | verdict |", "|---|---|---|---|"]
        for r in rows:
            out.append(f"| {r['setting']} | {r['mean']:.3f} ± {r['std']:.3f} | {r['gain_mean']:+.3f} ± {r['gain_std']:.3f} | {r['verdict']} |")
        out.append("")
    return "\n".join(out)
