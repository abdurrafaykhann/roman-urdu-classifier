"""How much does the normalizer collapse the vocabulary of real Roman Urdu text? Also writes mined variant candidates.

    python scripts/normalizer_report.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ruc.data.variants import mine_variants
from ruc.normalize import normalize

ROOT = Path(__file__).resolve().parents[1]
TOK = re.compile(r"\w+", re.U)


def main() -> None:
    rows = [json.loads(line)["text"] for line in open(ROOT / "data/interim/public_uci.jsonl", encoding="utf-8")]
    raw_vocab, norm_vocab, norm_nospell, changed, total = set(), set(), set(), 0, 0
    for t in rows:
        r = TOK.findall(t.lower())
        n = TOK.findall(normalize(t))
        s = TOK.findall(normalize(t, spelling=False))
        raw_vocab.update(r)
        norm_vocab.update(n)
        norm_nospell.update(s)
        total += len(r)
        changed += sum(a != b for a, b in zip(r, n, strict=False)) if len(r) == len(n) else 0
    report = {
        "messages": len(rows),
        "vocab_raw_lowercased": len(raw_vocab),
        "vocab_unicode_and_repeats_only": len(norm_nospell),
        "vocab_full_normalizer": len(norm_vocab),
        "tokens_changed_pct_of_length_preserving_messages": round(100 * changed / max(total, 1), 2),
    }
    out = ROOT / "data" / "interim"
    (out / "normalizer_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    cands = mine_variants(rows, min_count=8)
    (out / "variant_candidates.json").write_text(json.dumps(cands[:300], indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
