"""Train (if needed) and evaluate one model on a labeled file, write runs/<name>/metrics.json and update reports/results.md.

    python scripts/eval.py --model tfidf                         # trains on data/processed/train.jsonl
    python scripts/eval.py --model tfidf --no-normalizer
    python scripts/eval.py --model groq_zero --limit 100
    python scripts/eval.py --model groq_few

Default evaluation file is data/human/test.jsonl. If it does not exist yet, validation data is used and every output is
labeled "VAL (not the human test set)" so it can never be mistaken for a test result.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ruc.eval.cost import api_per_1k, self_hosted_per_1k
from ruc.eval.metrics import evaluate, markdown_table, measure_latency, summary_row
from ruc.models.base import load_jsonl

ROOT = Path(__file__).resolve().parents[1]


def load_env() -> None:
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["tfidf", "groq_zero", "groq_few"])
    ap.add_argument("--no-normalizer", action="store_true")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--eval-file", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--llm", choices=["groq", "gemini"], default="groq", help="hosted provider for the zero/few-shot models")
    ap.add_argument("--llm-model", default=None, help="model id for the hosted provider")
    ap.add_argument("--min-interval", type=float, default=2.2, help="seconds between hosted-API calls; Groq free tier is 8000 tokens/min per model")
    args = ap.parse_args()

    test_path = ROOT / "data" / "human" / "test.jsonl"
    if args.eval_file:
        eval_path, split = Path(args.eval_file), "custom"
    elif test_path.exists():
        eval_path, split = test_path, "TEST (human)"
    else:
        eval_path, split = ROOT / "data" / "processed" / "val.jsonl", "VAL (not the human test set)"
    rows = load_jsonl(eval_path)[: args.limit]
    train = load_jsonl(ROOT / "data" / "processed" / "train.jsonl")
    name = args.model + ("-nonorm" if args.no_normalizer else "") + (f"-{args.tag}" if args.tag else "") + f"-s{args.seed}"

    if args.model == "tfidf":
        from ruc.models.tfidf import TfidfClassifier

        model = TfidfClassifier(use_normalizer=not args.no_normalizer, seed=args.seed, name=name).fit(train)
        preds = model.predict([r["text"] for r in rows])
        lat = measure_latency(lambda t: model.predict([t]), [r["text"] for r in rows])
        size, cost = model.size_mb(), self_hosted_per_1k(lat["median_ms"])
    else:
        from ruc.gen.llm import Cache, CachedClient, GeminiClient, GroqClient
        from ruc.models.prompting import PromptClassifier, select_few_shot

        load_env()
        inner = GroqClient(args.llm_model, temperature=0.0, max_tokens=300) if args.llm == "groq" else GeminiClient(args.llm_model, temperature=0.0)
        client = CachedClient(inner, Cache(ROOT / "data" / "cache" / f"{args.llm}_eval.jsonl"), min_interval=args.min_interval, temperature_tag="t0")
        model = PromptClassifier(client, "zero" if args.model == "groq_zero" else "few", select_few_shot(train) if args.model == "groq_few" else None)
        preds = model.predict([r["text"] for r in rows])
        lat, size = {"median_ms": None}, None
        n = max(len(rows), 1)
        cost = api_per_1k(model.tokens_in / n, model.tokens_out / n)

    res = evaluate(rows, preds)
    res.update(model=name, split=split, eval_file=str(eval_path.name), seed=args.seed, latency=lat, size_mb=size, usd_per_1k=cost)
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "predictions.jsonl").write_text(
        "\n".join(json.dumps({**{k: r.get(k, "") for k in ("text", "intent", "mood", "lang", "source")}, **{"pred_" + k: p[k] for k in ("intent", "mood")}},
                             ensure_ascii=False) for r, p in zip(rows, preds, strict=True)), encoding="utf-8")
    row = summary_row(name, res, lat if lat.get("median_ms") else None, size, cost)
    print(f"split: {split}  n={len(rows)}")
    print(markdown_table([row]))


if __name__ == "__main__":
    main()
