"""JSONL stores for submissions and labels. Append-only, resumable, last write wins per key."""
from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

from ..labels import INTENTS, LANGS, MOODS
from .pii import find_pii


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # half-written last line
    return out


def append_jsonl(path: str | Path, rec: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def msg_id(text: str, contributor: str = "", card_id: str = "") -> str:
    return hashlib.sha1(f"{contributor}|{card_id}|{text.strip()}".encode()).hexdigest()[:12]


def add_submission(path: str | Path, text: str, contributor: str, card_id: str = "", source: str = "human") -> dict | None:
    """Store one volunteer message. Returns None (and stores nothing) when it is empty or contains PII."""
    text = " ".join(text.split())
    if not text or find_pii(text):
        return None
    rec = {"id": msg_id(text, contributor, card_id), "text": text, "contributor": contributor, "card_id": card_id, "source": source}
    if any(r["id"] == rec["id"] for r in read_jsonl(path)):
        return rec
    append_jsonl(path, rec)
    return rec


def import_csv(csv_path: str | Path, out_path: str | Path, contributor_col: str = "contributor") -> dict:
    """Import a Google-Forms-style CSV with columns card_id, message and optionally contributor. Skips PII rows."""
    kept = skipped = 0
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            text = row.get("message") or row.get("text") or ""
            rec = add_submission(out_path, text, row.get(contributor_col, "") or "csv", row.get("card_id", ""))
            if rec:
                kept += 1
            else:
                skipped += 1
    return {"imported": kept, "skipped_empty_or_pii": skipped}


def validate_label(label: dict) -> list[str]:
    errs = []
    if label.get("intent") not in INTENTS:
        errs.append("intent")
    if label.get("mood") not in MOODS:
        errs.append("mood")
    if label.get("lang") not in LANGS:
        errs.append("lang")
    return errs


def save_label(path: str | Path, item_id: str, annotator: str, intent: str, mood: str, lang: str, text: str = "",
               ambiguous: bool = False) -> dict:
    lab = {"id": item_id, "annotator": annotator, "intent": intent, "mood": mood, "lang": lang, "ambiguous": bool(ambiguous)}
    if text:
        lab["text"] = " ".join(text.split())
    errs = validate_label(lab)
    if errs:
        raise ValueError(f"invalid label fields: {errs}")
    append_jsonl(path, lab)
    return lab


def latest_labels(path: str | Path) -> dict[str, dict]:
    return {r["id"]: r for r in read_jsonl(path)}


def next_item(submissions: list[dict], labels: dict[str, dict], subset_ids: set[str] | None = None, seed: int = 0) -> dict | None:
    """First unlabeled item in a seeded random order (so the annotator never sees the contributor's card order)."""
    pool = [s for s in submissions if s["id"] not in labels and (subset_ids is None or s["id"] in subset_ids)]
    if not pool:
        return None
    return random.Random(seed).sample(pool, len(pool))[0]
