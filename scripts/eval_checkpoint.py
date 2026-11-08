"""Evaluate a saved model (encoder checkpoint dir, ONNX dir or TF-IDF pickle) on CPU and write runs/<name>/.

    python scripts/eval_checkpoint.py --path ../kaggle_results/encoder/checkpoints/encoder-s13 --name xlmr-cpu-s13 --split dev
    python scripts/eval_checkpoint.py --path onnx/encoder --name xlmr-onnx-int8-s13 --split test

Writes metrics.json (accuracy, macro-F1, per-language, per-source, CPU latency at batch 1, size) and predictions.jsonl.
Latency is measured here, on this CPU, never copied from a GPU run.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

from ruc.eval.cost import self_hosted_per_1k
from ruc.eval.metrics import evaluate, measure_latency
from ruc.models.base import load_jsonl
from ruc.serve.backends import load_backend

ROOT = Path(__file__).resolve().parents[1]


def dir_size_mb(p: Path) -> float:
    if p.is_file():
        return p.stat().st_size / 1e6
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--latency-n", type=int, default=120)
    a = ap.parse_args()
    if a.threads:
        import torch

        torch.set_num_threads(a.threads)
    rows = load_jsonl(ROOT / "data" / "human" / f"{a.split}.jsonl")
    backend = load_backend(a.path)
    preds = backend.predict([r["text"] for r in rows])
    res = evaluate(rows, preds)
    lat = measure_latency(lambda t: backend.predict([t]), [r["text"] for r in rows], warmup=5, limit=a.latency_n)
    size = dir_size_mb(Path(a.path) if not hasattr(backend, "file") else backend.file)
    res.update(model=a.name, split=f"{a.split.upper()} (human)", latency=lat, size_mb=size, usd_per_1k=self_hosted_per_1k(lat["median_ms"]),
               device="cpu", cpu=platform.processor() or platform.machine(), backend=backend.name)
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "predictions.jsonl").write_text(
        "\n".join(json.dumps({**{k: r.get(k, "") for k in ("text", "intent", "mood", "lang", "source")}, "pred_intent": p["intent"], "pred_mood": p["mood"]},
                             ensure_ascii=False) for r, p in zip(rows, preds, strict=True)), encoding="utf-8")
    print(f"{a.name} [{a.split}] intent F1 {res['intent']['macro_f1']:.3f} mood F1 {res['mood']['macro_f1']:.3f} "
          f"CPU median {lat['median_ms']:.1f} ms p95 {lat['p95_ms']:.1f} ms size {size:.0f} MB")


if __name__ == "__main__":
    main()
