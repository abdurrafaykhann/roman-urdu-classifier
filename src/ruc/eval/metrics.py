"""One evaluation implementation for every model. Pure numpy, no GPU, tested on tiny fixtures.

Macro F1 averages over the classes that appear in the gold labels, so a class with zero test examples cannot
silently drag the score to zero. Predictions outside that set still count as errors for the class they hit.
"""
from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np

from ..labels import INTENTS, LANGS, MOODS

TASKS = {"intent": INTENTS, "mood": MOODS}


def confusion(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> np.ndarray:
    idx = {lab: i for i, lab in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        if t in idx and p in idx:
            m[idx[t], idx[p]] += 1
    return m


def per_class(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> dict[str, dict]:
    out = {}
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred, strict=True))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred, strict=True))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred, strict=True))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    return out


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    present = [lab for lab in labels if any(t == lab for t in y_true)]
    if not present:
        return 0.0
    pc = per_class(y_true, y_pred, present)
    return float(np.mean([pc[lab]["f1"] for lab in present]))


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    return float(np.mean([t == p for t, p in zip(y_true, y_pred, strict=True)])) if len(y_true) else 0.0


def bootstrap_ci(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str], n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of macro F1, resampling messages."""
    rng = np.random.RandomState(seed)
    yt, yp = np.array(y_true), np.array(y_pred)
    n = len(yt)
    if n == 0:
        return 0.0, 0.0
    vals = []
    for _ in range(n_boot):
        i = rng.randint(0, n, n)
        vals.append(macro_f1(yt[i].tolist(), yp[i].tolist(), labels))
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))


def evaluate(rows: list[dict], preds: list[dict], n_boot: int = 500, seed: int = 0) -> dict:
    """rows: gold dicts with intent, mood, lang. preds: dicts with intent, mood and optional `valid`. Same order."""
    if len(rows) != len(preds):
        raise ValueError("rows and preds must have the same length")
    res: dict = {"n": len(rows)}
    for task, labels in TASKS.items():
        yt, yp = [r[task] for r in rows], [p[task] for p in preds]
        lo, hi = bootstrap_ci(yt, yp, labels, n_boot, seed)
        res[task] = {
            "accuracy": accuracy(yt, yp),
            "macro_f1": macro_f1(yt, yp, labels),
            "macro_f1_ci95": [lo, hi],
            "per_class": per_class(yt, yp, labels),
            "confusion": confusion(yt, yp, labels).tolist(),
            "labels": list(labels),
        }
    both = [r["intent"] == p["intent"] and r["mood"] == p["mood"] for r, p in zip(rows, preds, strict=True)]
    res["exact_match_both"] = float(np.mean(both)) if both else 0.0
    res["json_valid_rate"] = float(np.mean([p.get("valid", True) for p in preds])) if preds else 0.0
    res["by_lang"] = {}
    for lang in LANGS:
        idx = [i for i, r in enumerate(rows) if r.get("lang") == lang]
        if not idx:
            continue
        sub = {"n": len(idx)}
        for task, labels in TASKS.items():
            yt, yp = [rows[i][task] for i in idx], [preds[i][task] for i in idx]
            sub[task] = {"accuracy": accuracy(yt, yp), "macro_f1": macro_f1(yt, yp, labels)}
        res["by_lang"][lang] = sub
    sources = sorted({r.get("source", "") for r in rows} - {""})
    if len(sources) > 1:  # e.g. human-written vs AI-written test messages: report them separately
        res["by_source"] = {}
        for src in sources:
            idx = [i for i, r in enumerate(rows) if r.get("source") == src]
            sub = {"n": len(idx)}
            for task, labels in TASKS.items():
                yt, yp = [rows[i][task] for i in idx], [preds[i][task] for i in idx]
                sub[task] = {"accuracy": accuracy(yt, yp), "macro_f1": macro_f1(yt, yp, labels)}
            res["by_source"][src] = sub
    res["class_counts"] = {t: dict(Counter(r[t] for r in rows)) for t in TASKS}
    return res


def aggregate_seeds(results: list[dict]) -> dict:
    """mean and std of headline numbers across runs with different seeds."""
    def ms(vals):
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}

    out = {"runs": len(results)}
    for task in TASKS:
        out[task] = {"accuracy": ms([r[task]["accuracy"] for r in results]), "macro_f1": ms([r[task]["macro_f1"] for r in results])}
    return out


def measure_latency(predict_one: Callable[[str], object], texts: Sequence[str], warmup: int = 5, limit: int = 200) -> dict:
    """Per-message latency in ms with batch size 1. Warm-up calls are not counted."""
    texts = list(texts)[:limit]
    for t in texts[:warmup]:
        predict_one(t)
    times = []
    for t in texts:
        t0 = time.perf_counter()
        predict_one(t)
        times.append((time.perf_counter() - t0) * 1000)
    if not times:
        return {"n": 0, "median_ms": 0.0, "p95_ms": 0.0}
    return {"n": len(times), "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}


def summary_row(name: str, res: dict, latency: dict | None = None, size_mb: float | None = None, cost_1k: float | None = None) -> dict:
    return {
        "model": name,
        "intent_acc": res["intent"]["accuracy"], "intent_f1": res["intent"]["macro_f1"],
        "mood_acc": res["mood"]["accuracy"], "mood_f1": res["mood"]["macro_f1"],
        "json_valid": res["json_valid_rate"],
        "cpu_ms_median": latency["median_ms"] if latency else None,
        "size_mb": size_mb, "usd_per_1k": cost_1k,
    }


def markdown_table(rows: list[dict]) -> str:
    cols = ["model", "intent_acc", "intent_f1", "mood_acc", "mood_f1", "json_valid", "cpu_ms_median", "size_mb", "usd_per_1k"]
    head = ["Model", "Intent acc", "Intent macro-F1", "Mood acc", "Mood macro-F1", "Valid JSON", "CPU ms/msg", "Size MB", "$ / 1k msgs"]

    def fmt(v):
        if v is None:
            return "n/a"
        if isinstance(v, float):
            return f"{v:.3f}" if v < 10 else f"{v:.1f}"
        return str(v)

    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines)
