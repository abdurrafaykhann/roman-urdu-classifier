"""Evaluate an Ollama model (the GGUF-quantized LoRA classifier) on the test set, CPU only, and write runs/<name>/.

    python scripts/eval_ollama.py --model sweetcrumbs-classifier --name lora-ollama-q8-cpu-s13
Uses num_gpu=0 so the latency is a CPU latency. Messages are sent one at a time (batch size 1). Resumable through a cache file.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import httpx
import numpy as np

from ruc.eval.cost import self_hosted_per_1k
from ruc.eval.metrics import evaluate
from ruc.models.base import load_jsonl
from ruc.parse import parse_prediction

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gguf", default=None, help="path of the .gguf, only to report its size")
    a = ap.parse_args()
    rows = load_jsonl(ROOT / "data" / "human" / "test.jsonl")[: a.limit]
    cache_path = ROOT / "data" / "cache" / f"{a.name}.jsonl"
    done = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["text"]] = r
    preds, times = [], []
    with open(cache_path, "a", encoding="utf-8", newline="\n") as f:
        for i, row in enumerate(rows):
            if row["text"] in done:
                rec = done[row["text"]]
            else:
                t0 = time.perf_counter()
                r = httpx.post(f"{a.host}/api/generate", json={"model": a.model, "prompt": row["text"], "stream": False,
                                                                "options": {"temperature": 0, "num_predict": 24, "num_gpu": 0}}, timeout=600)
                rec = {"text": row["text"], "raw": r.json().get("response", ""), "ms": (time.perf_counter() - t0) * 1000}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            p = parse_prediction(rec["raw"])
            preds.append({"intent": p.intent, "mood": p.mood, "valid": p.valid})
            times.append(rec["ms"])
            if i % 25 == 0:
                print(i, "of", len(rows), f"last {rec['ms']:.0f} ms", flush=True)
    res = evaluate(rows, preds)
    # the first request of a run includes the model load; report it separately and keep it out of the median
    steady = times[1:] or times
    lat = {"n": len(steady), "median_ms": float(np.median(steady)), "p95_ms": float(np.percentile(steady, 95)), "first_call_ms": times[0]}
    size = Path(a.gguf).stat().st_size / 1e6 if a.gguf else None
    res.update(model=a.name, split="TEST (human)", latency=lat, size_mb=size, usd_per_1k=self_hosted_per_1k(lat["median_ms"]), device="cpu",
               cpu=platform.processor() or platform.machine(), backend=f"ollama:{a.model} (num_gpu=0)")
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "predictions.jsonl").write_text("\n".join(json.dumps({**{k: r.get(k, "") for k in ("text", "intent", "mood", "lang", "source")},
                                                                  "pred_intent": p["intent"], "pred_mood": p["mood"]}, ensure_ascii=False)
                                                     for r, p in zip(rows, preds, strict=True)), encoding="utf-8")
    print(f"{a.name}: intent F1 {res['intent']['macro_f1']:.3f} mood F1 {res['mood']['macro_f1']:.3f} valid JSON {res['json_valid_rate']:.3f} "
          f"CPU median {lat['median_ms']:.0f} ms p95 {lat['p95_ms']:.0f} ms")


if __name__ == "__main__":
    main()
