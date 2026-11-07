"""Error analysis: group failures by likely cause with transparent rules, so every cluster can be inspected and argued with."""
from __future__ import annotations

import re
from collections import Counter

from ..normalize import normalize

SARCASM = ("wah", "waah", "wow", "kamal", "great service", "thanks for nothing", "shabash", "bohat khoob", "👏", "well done", "واہ", "کمال")
INTENT_CUES = {
    "order_status": ("kahan", "where is", "status", "kitni der", "ready hai", "کہاں"),
    "complaint": ("kharab", "ghalat", "wrong", "stale", "baasi", "crushed", "kuchla", "late", "missing", "kam hain", "bakwas", "خراب", "غلط"),
    "payment": ("payment", "jazzcash", "easypaisa", "account", "card", "advance", "ادائیگی"),
    "delivery_or_area": ("deliver", "delivery", "charges", "area", "ڈیلیور", "ڈیلیوری"),
    "price_or_menu": ("price", "rate", "kitne ka", "kitna", "how much", "menu", "قیمت", "ریٹ"),
    "custom_cake": ("theme", "fondant", "wedding", "photo", "figure", "tier", "shaadi", "تھیم", "شادی"),
    "order": ("order", "chahiye", "cancel", "confirm", "want", "آرڈر", "چاہیے"),
}
PRIORITY = ["label_ambiguous", "sarcasm", "multi_intent", "mood_only", "urdu_script", "very_short", "noisy_spelling", "other"]


def cues(text: str) -> set[str]:
    t = text.lower()
    return {intent for intent, ws in INTENT_CUES.items() if any(w in t for w in ws)}


def noise_level(text: str) -> int:
    """How many tokens the normalizer had to change (spelling variants, repeated letters)."""
    a, b = re.findall(r"\w+", text.lower()), re.findall(r"\w+", normalize(text))
    return sum(x != y for x, y in zip(a, b, strict=False)) + abs(len(a) - len(b))


def tag_error(row: dict, pred: dict) -> list[str]:
    """All applicable cause tags for one misclassified message (order = PRIORITY)."""
    text, tags = row["text"], []
    if row.get("ambiguous"):
        tags.append("label_ambiguous")
    if any(s in text.lower() for s in SARCASM) and row["mood"] in ("unhappy", "angry"):
        tags.append("sarcasm")
    if len(cues(text)) >= 2 and pred["intent"] != row["intent"]:
        tags.append("multi_intent")
    if pred["intent"] == row["intent"] and pred["mood"] != row["mood"]:
        tags.append("mood_only")
    if row.get("lang") == "urdu_script":
        tags.append("urdu_script")
    if len(text.split()) <= 3:
        tags.append("very_short")
    if noise_level(text) >= 2:
        tags.append("noisy_spelling")
    return tags or ["other"]


def analyze(rows: list[dict], preds: list[dict], examples_per_cause: int = 4) -> dict:
    """Failure = intent or mood wrong. Each failure is assigned to its highest-priority tag; all tags are also counted."""
    errors = [(r, p) for r, p in zip(rows, preds, strict=True) if r["intent"] != p["intent"] or r["mood"] != p["mood"]]
    primary: Counter[str] = Counter()
    anytag: Counter[str] = Counter()
    ex: dict[str, list[dict]] = {}
    pairs: Counter[str] = Counter()
    for r, p in errors:
        tags = tag_error(r, p)
        main = min(tags, key=PRIORITY.index)
        primary[main] += 1
        anytag.update(tags)
        if r["intent"] != p["intent"]:
            pairs[f"intent: {r['intent']} -> {p['intent']}"] += 1
        if r["mood"] != p["mood"]:
            pairs[f"mood: {r['mood']} -> {p['mood']}"] += 1
        bucket = ex.setdefault(main, [])
        if len(bucket) < examples_per_cause:
            bucket.append({"text": r["text"], "gold": f"{r['intent']}/{r['mood']}", "pred": f"{p['intent']}/{p['mood']}", "tags": tags})
    return {"n": len(rows), "errors": len(errors), "error_rate": len(errors) / max(len(rows), 1), "by_primary_cause": dict(primary.most_common()),
            "by_any_tag": dict(anytag.most_common()), "top_confusions": pairs.most_common(10), "examples": ex}


def to_markdown(rep: dict, title: str = "Error analysis") -> str:
    out = [f"### {title}", "", f"{rep['errors']} of {rep['n']} messages have a wrong intent or mood ({100 * rep['error_rate']:.1f}%).", "",
           "| Cause (first matching rule) | Errors |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in rep["by_primary_cause"].items()]
    out += ["", "Most common confusions:", ""] + [f"- {k}: {v}" for k, v in rep["top_confusions"]] + [""]
    for cause, items in rep["examples"].items():
        out += [f"**{cause}**", ""] + [f"- `{i['text']}`: gold {i['gold']}, predicted {i['pred']}" for i in items] + [""]
    return "\n".join(out)
