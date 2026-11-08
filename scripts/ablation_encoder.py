"""Summarise the encoder augmentation / normalizer ablation from the Kaggle runs (3 seeds each) with the same rule as the TF-IDF ablation.

    python scripts/ablation_encoder.py          # reads runs/encoder*-s*/metrics.json, writes reports/ablation_encoder.md
"""
from __future__ import annotations

import json
from pathlib import Path

from ruc.eval.ablation import summarize, to_markdown

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {"base": "encoder", "spelling": "encoder-aug-spelling", "vowels": "encoder-aug-vowels", "typos": "encoder-aug-typos",
            "codeswitch": "encoder-aug-codeswitch", "emoji": "encoder-aug-emoji", "all": "encoder-aug-all", "no normalizer": "encoder-nonorm"}
SEEDS = (13, 42, 2026)


def main() -> None:
    scores: dict[str, dict[str, list[float]]] = {"intent macro-F1": {}, "mood macro-F1": {}}
    for label, prefix in SETTINGS.items():
        for seed in SEEDS:
            m = json.loads((ROOT / "runs" / f"{prefix}-s{seed}" / "metrics.json").read_text(encoding="utf-8"))
            scores["intent macro-F1"].setdefault(label, []).append(m["intent"]["macro_f1"])
            scores["mood macro-F1"].setdefault(label, []).append(m["mood"]["macro_f1"])
    summ = {k: summarize(v) for k, v in scores.items()}
    md = to_markdown("XLM-R base + 2 heads, augmentation ablation on the 275-message test set, seeds 13/42/2026. A change counts only if the gain is "
                     "positive, beyond 2x the seed spread and at least 0.02 macro-F1.", summ)
    (ROOT / "reports" / "ablation_encoder.md").write_text(md, encoding="utf-8")
    (ROOT / "reports" / "ablation_encoder.json").write_text(json.dumps({"scores": scores, "summary": summ}, indent=1), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
