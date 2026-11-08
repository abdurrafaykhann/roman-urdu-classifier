"""CPU speed comparison on the same messages: encoder (torch fp32), ONNX fp32, ONNX int8, and an Ollama model if it is running.

    python scripts/bench_cpu.py --encoder checkpoints/encoder-s13 --onnx onnx/encoder --ollama sweetcrumbs-classifier --n 100
Writes reports/speed.md. Reports median and p95 milliseconds per message at batch size 1, after warm-up.
"""
from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import httpx

from ruc.eval.metrics import measure_latency
from ruc.models.base import load_jsonl
from ruc.parse import parse_prediction

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = ("You classify WhatsApp messages sent to Sweet Crumbs Bakery in Karachi (English, Roman Urdu, Urdu script or mixed). "
          'Reply with only JSON: {"intent": ..., "mood": ...}.')


def ollama_predict(model: str, host: str = "http://localhost:11434"):
    def f(text: str):
        r = httpx.post(f"{host}/api/generate", json={"model": model, "prompt": text, "stream": False, "options": {"temperature": 0, "num_predict": 24}},
                       timeout=120)
        return parse_prediction(r.json()["response"])
    return f


def fmt_size(s):
    return "n/a" if s is None else f"{s:.0f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder")
    ap.add_argument("--onnx")
    ap.add_argument("--ollama")
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    test = ROOT / "data" / "human" / "test.jsonl"
    texts = [r["text"] for r in load_jsonl(test if test.exists() else ROOT / "data/processed/val.jsonl")][: a.n]
    rows = []
    if a.encoder:
        from ruc.models.encoder import EncoderClassifier

        c = EncoderClassifier.load(a.encoder)
        rows.append(("encoder torch fp32", measure_latency(lambda t: c.predict([t]), texts), c.size_mb()))
    if a.onnx:
        from ruc.serve.backends import OnnxBackend

        for q in (False, True):  # fp32 first, then the int8 copy if the export has one
            if q and not (Path(a.onnx) / "model.int8.onnx").exists():
                continue
            b = OnnxBackend(a.onnx, quantized=q)
            rows.append((f"encoder ONNX {'int8' if q else 'fp32'}", measure_latency(lambda t, b=b: b.predict([t]), texts), b.file.stat().st_size / 1e6))
    if a.ollama:
        rows.append((f"Ollama {a.ollama}", measure_latency(ollama_predict(a.ollama), texts, warmup=3), None))
    lines = [f"CPU: {platform.processor() or platform.machine()}, Python {platform.python_version()}, {time.strftime('%Y-%m-%d')}, n={len(texts)} messages, batch size 1", "",
             "| Model | median ms | p95 ms | size MB |", "|---|---|---|---|"]
    lines += [f"| {n} | {lat['median_ms']:.1f} | {lat['p95_ms']:.1f} | {fmt_size(s)} |" for n, lat, s in rows]
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "speed.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
