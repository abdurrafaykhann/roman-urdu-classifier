"""Cheap augmentation + normalizer ablation with the TF-IDF baseline (5 seeds). The encoder version runs on Kaggle
(notebooks/kaggle_train_encoder.ipynb) and is summarised with the same ruc.eval.ablation code.

    python scripts/ablation_tfidf.py
Writes reports/ablation_tfidf.md and reports/ablation_tfidf.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ruc.eval.ablation import SETTINGS, augment_rows, summarize, to_markdown
from ruc.eval.metrics import macro_f1
from ruc.labels import INTENTS, MOODS
from ruc.models.base import load_jsonl
from ruc.models.tfidf import TfidfClassifier

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[13, 42, 2026, 7, 99])
    ap.add_argument("--copies", type=int, default=1)
    args = ap.parse_args()
    test = ROOT / "data" / "human" / "test.jsonl"
    split, eval_rows = ("TEST (human)", load_jsonl(test)) if test.exists() else ("VAL (not the human test set)", load_jsonl(ROOT / "data/processed/val.jsonl"))
    train = load_jsonl(ROOT / "data" / "processed" / "train.jsonl")
    texts = [r["text"] for r in eval_rows]
    scores: dict[str, dict[str, list[float]]] = {"intent macro-F1": {}, "mood macro-F1": {}}
    settings = {**SETTINGS, "no normalizer": []}
    for name, ops in settings.items():
        for seed in args.seeds:
            m = TfidfClassifier(use_normalizer=name != "no normalizer", seed=seed).fit(augment_rows(train, ops, seed, args.copies))
            p = m.predict(texts)
            scores["intent macro-F1"].setdefault(name, []).append(macro_f1([r["intent"] for r in eval_rows], [x["intent"] for x in p], INTENTS))
            scores["mood macro-F1"].setdefault(name, []).append(macro_f1([r["mood"] for r in eval_rows], [x["mood"] for x in p], MOODS))
        print(name, [round(v[-1], 3) for v in scores.values() for v in [v[name]]])
    summ = {k: summarize(v) for k, v in scores.items()}
    md = to_markdown(f"TF-IDF + LR augmentation ablation, evaluated on {split}, seeds {args.seeds}", summ)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "ablation_tfidf.md").write_text(md, encoding="utf-8")
    (ROOT / "reports" / "ablation_tfidf.json").write_text(json.dumps({"split": split, "seeds": args.seeds, "scores": scores, "summary": summ}, indent=1), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
