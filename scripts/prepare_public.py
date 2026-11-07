"""Download (optional) and prepare public Roman Urdu data.

    python scripts/prepare_public.py --download     # fetches the UCI zip (1.6 MB, CC BY 4.0) into data/raw/
    python scripts/prepare_public.py                # uses what is already in data/raw/
"""
from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

from ruc.data.public import (
    UCI_ROMAN_URDU,
    dedupe_exact,
    load_uci_roman_urdu,
    source_manifest,
    stats,
    write_jsonl,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "uci_roman_urdu"
ZIP_URL = "https://archive.ics.uci.edu/static/public/458/roman+urdu+data+set.zip"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    csv_path = RAW / "Roman Urdu DataSet.csv"
    if args.download and not csv_path.exists():
        zpath = RAW / "ru.zip"
        urllib.request.urlretrieve(ZIP_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():  # only the expected csv, never a path from the archive
                if name == csv_path.name:
                    z.extract(name, RAW)
    if not csv_path.exists():
        raise SystemExit(f"missing {csv_path}; run with --download")
    rows = load_uci_roman_urdu(csv_path)
    clean = dedupe_exact(rows)
    out = ROOT / "data" / "interim"
    write_jsonl(clean, out / "public_uci.jsonl")
    report = {"raw_rows": len(rows), "after_dedupe": stats(clean), "manifest": source_manifest(UCI_ROMAN_URDU, csv_path, len(clean))}
    (out / "public_stats.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "manifest"}, indent=2))


if __name__ == "__main__":
    main()
