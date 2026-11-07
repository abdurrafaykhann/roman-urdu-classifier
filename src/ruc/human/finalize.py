"""Turn volunteer submissions + the primary annotator's labels into data/human/test.jsonl and dev.jsonl."""
from __future__ import annotations

from collections import Counter

from ..data.dedupe import dedupe
from ..data.split import class_balance, group_split
from ..labels import INTENTS, MOODS
from .pii import find_pii

FLOORS = {"intent": 25, "mood": 30}  # minimum test count per class we aim for; shortfalls are reported, not hidden


def build_gold(submissions: list[dict], labels: dict[str, dict]) -> list[dict]:
    """Rows for every submission that has a label. The annotator may have corrected the text; PII is rechecked."""
    rows = []
    for s in submissions:
        lab = labels.get(s["id"])
        if not lab:
            continue
        text = lab.get("text") or s["text"]
        if find_pii(text):
            continue
        rows.append({
            "id": s["id"], "text": text, "intent": lab["intent"], "mood": lab["mood"], "lang": lab["lang"],
            "ambiguous": bool(lab.get("ambiguous")), "source": s.get("source", "human"), "scenario_id": s.get("card_id") or s["id"],
            "contributor": s.get("contributor", ""),
        })
    return rows


def split_test_dev(rows: list[dict], test_frac: float = 0.8, seed: int = 13) -> tuple[dict[str, list[dict]], dict]:
    kept, dd = dedupe(rows, 0.85)  # volunteers sometimes send the same message twice
    splits = group_split(kept, {"test": test_frac, "dev": 1 - test_frac}, seed=seed)
    return splits, dd


def floor_shortfalls(test: list[dict]) -> dict[str, dict[str, int]]:
    """Classes with fewer test messages than the floor, so more cards can be handed out for exactly those."""
    ci, cm = Counter(r["intent"] for r in test), Counter(r["mood"] for r in test)
    return {
        "intent": {k: ci.get(k, 0) for k in INTENTS if ci.get(k, 0) < FLOORS["intent"]},
        "mood": {k: cm.get(k, 0) for k in MOODS if cm.get(k, 0) < FLOORS["mood"]},
    }


def summary(splits: dict[str, list[dict]]) -> dict:
    return {name: class_balance(rows) for name, rows in splits.items()}
