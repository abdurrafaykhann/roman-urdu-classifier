"""Serving backends behind one interface: predict(texts) and explain(text, task).

tfidf   -> pickle written by TfidfClassifier.save (explain = occlusion)
encoder -> directory written by EncoderClassifier.save (explain = integrated gradients)
onnx    -> directory with model.onnx (+ tokenizer/, config.json) from scripts/export_onnx.py (explain = occlusion)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..explain.ig import occlusion
from ..labels import INTENTS, MOODS
from ..normalize import normalize


class Backend:
    name = "backend"

    def predict(self, texts: list[str]) -> list[dict]:  # pragma: no cover - interface
        raise NotImplementedError

    def explain(self, text: str, task: str = "intent") -> dict | None:
        return occlusion(self.predict, text, task)


class TfidfBackend(Backend):
    def __init__(self, clf):
        self.clf, self.name = clf, "tfidf-lr"

    def predict(self, texts):
        return self.clf.predict(texts)


class EncoderBackend(Backend):
    def __init__(self, clf):
        self.clf, self.name = clf, "xlmr-multitask"

    def predict(self, texts):
        return self.clf.predict(texts)

    def explain(self, text, task="intent"):
        from ..explain.ig import integrated_gradients

        return integrated_gradients(self.clf, text, task, steps=24)


class OnnxBackend(Backend):
    def __init__(self, directory: str | Path, quantized: bool = False):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        d = Path(directory)
        # fp32 is the default: int8 dynamic quantization cost about 9 macro-F1 points on this model (reports/quantization.md)
        f = d / ("model.int8.onnx" if (quantized or not (d / "model.onnx").exists()) and (d / "model.int8.onnx").exists() else "model.onnx")
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(str(f), so, providers=["CPUExecutionProvider"])
        self.tok = AutoTokenizer.from_pretrained(d / "tokenizer")
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.max_len, self.use_norm = cfg.get("max_len", 64), cfg.get("use_normalizer", True)
        self.name = f"onnx:{f.name}"
        self.file = f

    def predict(self, texts):
        prep = [normalize(t) if self.use_norm else t for t in texts]
        enc = self.tok(prep, padding=True, truncation=True, max_length=self.max_len, return_tensors="np")
        li, lm = self.sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})
        out = []
        for a, b in zip(_softmax(li), _softmax(lm), strict=True):
            out.append({"intent": INTENTS[int(a.argmax())], "mood": MOODS[int(b.argmax())], "valid": True,
                        "intent_proba": dict(zip(INTENTS, map(float, a), strict=True)), "mood_proba": dict(zip(MOODS, map(float, b), strict=True))})
        return out


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def load_backend(path: str | Path) -> Backend:
    p = Path(path)
    if p.is_file() and p.suffix == ".pkl":
        from ..models.tfidf import TfidfClassifier

        return TfidfBackend(TfidfClassifier.load(p))
    if p.is_dir() and (p / "heads.pt").exists():
        from ..models.encoder import EncoderClassifier

        return EncoderBackend(EncoderClassifier.load(p))
    if p.is_dir() and ((p / "model.onnx").exists() or (p / "model.int8.onnx").exists()):
        return OnnxBackend(p)
    raise FileNotFoundError(f"no model found at {p}")


def decide_flag(pred: dict, threshold: float = 0.6) -> dict:
    """Human-takeover rule used by the API and the agent integration: confident `angry` mood, or an angry-sounding complaint."""
    p_angry = float(pred.get("mood_proba", {}).get("angry", 1.0 if pred.get("mood") == "angry" else 0.0))
    flag = pred.get("mood") == "angry" and p_angry >= threshold
    return {"flag_for_human": flag, "reason": f"angry mood (p={p_angry:.2f} >= {threshold})" if flag else ""}
