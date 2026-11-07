"""Loaders for public Roman Urdu text, each with its license recorded next to the data.

Public data is used for (a) mining Roman Urdu spelling variants and (b) auxiliary, weakly-labeled mood signal.
It never goes into the test or dev sets. Sentiment is not mood: positive->happy, neutral->neutral, negative->unhappy
is a weak mapping and there is no angry label in it.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from ..lang import detect_language


@dataclass(frozen=True)
class SourceInfo:
    name: str
    url: str
    license: str
    license_checked: str  # date the license page was read
    attribution: str
    use: str


UCI_ROMAN_URDU = SourceInfo(
    name="UCI Roman Urdu Data Set",
    url="https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set",
    license="CC BY 4.0",
    license_checked="2026-11-07",
    attribution="Sharf, Z. and Rahman, S. U. (2018). Roman Urdu Data Set. UCI Machine Learning Repository.",
    use="spelling-variant mining; weak mood signal (positive/neutral/negative)",
)

SENTIMENT_TO_MOOD = {"positive": "happy", "neutral": "neutral", "negative": "unhappy", "neative": "unhappy"}  # sic: one typo in source


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_uci_roman_urdu(csv_path: str | Path) -> list[dict]:
    """Rows: text, sentiment, mood_weak, lang, source. Skips empty text and unknown labels."""
    rows: list[dict] = []
    with open(csv_path, encoding="utf-8", errors="replace", newline="") as f:
        for rec in csv.reader(f):
            if len(rec) < 2:
                continue
            text, label = rec[0].strip(), rec[1].strip().lower()
            if not text or label not in SENTIMENT_TO_MOOD:
                continue
            rows.append(
                {
                    "text": text,
                    "sentiment": label if label != "neative" else "negative",
                    "mood_weak": SENTIMENT_TO_MOOD[label],
                    "lang": detect_language(text),
                    "source": "uci_roman_urdu",
                }
            )
    return rows


def dedupe_exact(rows: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out = []
    for r in rows:
        key = " ".join(r["text"].lower().split())
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def stats(rows: list[dict]) -> dict:
    n = len(rows)
    lens = sorted(len(r["text"].split()) for r in rows) or [0]
    return {
        "n": n,
        "mood_weak": dict(Counter(r["mood_weak"] for r in rows)),
        "lang": dict(Counter(r["lang"] for r in rows)),
        "words_median": lens[n // 2] if n else 0,
        "words_p95": lens[int(n * 0.95)] if n else 0,
    }


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def source_manifest(info: SourceInfo, file: Path, n_rows: int) -> dict:
    return {**asdict(info), "file": file.name, "sha256": sha256_file(file), "rows_after_dedupe": n_rows}
