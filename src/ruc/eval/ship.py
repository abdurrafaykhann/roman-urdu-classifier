"""The ship decision rule, fixed in PLAN.md before any result was seen:

among candidates whose CPU latency is within the budget, pick the highest mean macro-F1 (intent and mood averaged);
differences smaller than `tie_margin` count as ties, and ties go to the smaller model, then to the one that can explain itself.
"""
from __future__ import annotations


def choose_ship(candidates: list[dict], latency_budget_ms: float = 100.0, tie_margin: float = 0.01) -> dict:
    """candidates: dicts with name, score, latency_ms (CPU, batch 1; None if unmeasured), size_mb, explainable.
    Returns {"winner": name|None, "eligible": [...], "excluded": {name: reason}, "reason": str}."""
    eligible, excluded = [], {}
    for c in candidates:
        if c.get("latency_ms") is None:
            excluded[c["name"]] = "no CPU latency measured (hosted API or not benchmarked)"
        elif c["latency_ms"] > latency_budget_ms:
            excluded[c["name"]] = f"{c['latency_ms']:.0f} ms exceeds the {latency_budget_ms:.0f} ms budget"
        else:
            eligible.append(c)
    if not eligible:
        return {"winner": None, "eligible": [], "excluded": excluded, "reason": "no candidate meets the latency budget"}
    top = max(c["score"] for c in eligible)
    near = [c for c in eligible if top - c["score"] <= tie_margin]
    near.sort(key=lambda c: (c.get("size_mb") if c.get("size_mb") is not None else 1e9, not c.get("explainable", False), -c["score"]))
    w = near[0]
    why = f"highest score among eligible ({top:.3f})" if len(near) == 1 else (
        f"{len(near)} candidates within {tie_margin:.2f} of the best score ({top:.3f}); chose the smallest")
    return {"winner": w["name"], "eligible": [c["name"] for c in eligible], "excluded": excluded, "reason": why}
