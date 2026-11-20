"""POST /api/classify (see ../index.py)  {"text": "...", "model": "tfidf" | "gemini" | "both"}

Returns one result per model: intent, mood, confidences, the human-takeover flag, latency and (for TF-IDF) the words that drove the intent.
TF-IDF runs inside this function (10 MB, about 2 ms). Gemini few-shot calls Google with GEMINI_API_KEY from the environment; if the key is
missing or the free-tier limit is hit, that result carries an error message and the page falls back to the TF-IDF result.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ruc.labels import INTENTS, MOODS  # noqa: E402
from ruc.models.tfidf import TfidfClassifier  # noqa: E402
from ruc.parse import parse_prediction  # noqa: E402

MAX_CHARS = 400
FLAG_THRESHOLD = 0.6
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
GEMINI_PER_MINUTE = int(os.environ.get("GEMINI_PER_MINUTE", "12"))  # per visitor IP, per warm instance: a cheap guard for the free quota

_tfidf: TfidfClassifier | None = None
_system: str | None = None
_calls: dict[str, deque] = defaultdict(deque)


def tfidf() -> TfidfClassifier:
    global _tfidf
    if _tfidf is None:
        _tfidf = TfidfClassifier.load(HERE / "model" / "tfidf.pkl")  # a file this project built itself
    return _tfidf


def fewshot_system() -> str:
    global _system
    if _system is None:
        _system = (HERE / "model" / "fewshot_system.txt").read_text(encoding="utf-8")
    return _system


def flag(mood: str, mood_proba: dict | None) -> dict:
    p = float((mood_proba or {}).get("angry", 1.0 if mood == "angry" else 0.0))
    on = mood == "angry" and p >= FLAG_THRESHOLD
    return {"flag_for_human": on, "flag_reason": f"angry mood (p={p:.2f} >= {FLAG_THRESHOLD})" if on else ""}


def top(proba: dict, k: int = 4) -> list[dict]:
    return [{"label": c, "p": round(float(p), 4)} for c, p in sorted(proba.items(), key=lambda kv: -kv[1])[:k]]


def run_tfidf(text: str) -> dict:
    t0 = time.perf_counter()
    clf = tfidf()
    pred = clf.predict([text])[0]
    words = text.split()
    scores = []
    if 1 < len(words) <= 60:
        # occlusion: how much does the predicted intent's probability drop when one word is removed
        variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
        base = pred["intent_proba"][pred["intent"]]
        after = clf.predict(variants)
        scores = [round(base - a["intent_proba"][pred["intent"]], 4) for a in after]
    elif words:
        scores = [0.0] * len(words)
    return {
        "model": "tfidf", "label": "TF-IDF + logistic regression", "intent": pred["intent"], "mood": pred["mood"],
        "intent_top": top(pred["intent_proba"]), "mood_top": top(pred["mood_proba"]), **flag(pred["mood"], pred["mood_proba"]),
        "words": words, "scores": scores, "ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def run_gemini(text: str, ip: str) -> dict:
    out = {"model": "gemini", "label": f"Gemini few-shot ({GEMINI_MODEL})"}
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        return {**out, "error": "The Gemini model is not switched on for this demo. The TF-IDF result is still available."}
    now = time.time()
    q = _calls[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= GEMINI_PER_MINUTE:
        return {**out, "error": "Too many requests from you in the last minute. Wait a bit, or use the fast model."}
    q.append(now)
    body = {"systemInstruction": {"parts": [{"text": fewshot_system()}]},
            "contents": [{"role": "user", "parts": [{"text": f"Message: {text}\nJSON:"}]}],
            "generationConfig": {"temperature": 0.0}}
    req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
                                 data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={"content-type": "application/json", "x-goog-api-key": key})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = json.load(r)["candidates"][0]["content"]["parts"][0]["text"]
    except urllib.error.HTTPError as e:
        msg = "Gemini's free-tier limit was reached for now. Try again in a minute, or use the fast model." if e.code == 429 else f"Gemini returned an error ({e.code})."
        return {**out, "error": msg}
    except Exception:  # network, timeout, unexpected response shape
        return {**out, "error": "Gemini did not answer in time. Try again, or use the fast model."}
    p = parse_prediction(raw)
    if not p.valid:
        return {**out, "error": "Gemini's answer could not be read. Try again."}
    return {**out, "intent": p.intent, "mood": p.mood, "intent_top": [{"label": p.intent, "p": None}], "mood_top": [{"label": p.mood, "p": None}],
            **flag(p.mood, None), "ms": round((time.perf_counter() - t0) * 1000, 1)}


def classify(payload: dict, ip: str) -> tuple[int, dict]:
    text = str(payload.get("text", "")).strip()
    which = payload.get("model", "both")
    if not text:
        return 400, {"error": "Type a message first."}
    if len(text) > MAX_CHARS:
        return 400, {"error": f"Keep the message under {MAX_CHARS} characters."}
    if which not in ("tfidf", "gemini", "both"):
        return 400, {"error": "model must be tfidf, gemini or both"}
    results = []
    if which in ("tfidf", "both"):
        results.append(run_tfidf(text))
    if which in ("gemini", "both"):
        results.append(run_gemini(text, ip))
    return 200, {"results": results, "intents": list(INTENTS), "moods": list(MOODS)}


class handler(BaseHTTPRequestHandler):
    def _send(self, code: int, obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("cache-control", "no-store")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):  # noqa: N802 - the name http.server expects
        try:
            n = int(self.headers.get("content-length", "0"))
            payload = json.loads(self.rfile.read(min(n, 4096)) or b"{}")
        except Exception:
            return self._send(400, {"error": "Send JSON like {\"text\": \"...\"}."})
        ip = (self.headers.get("x-forwarded-for") or "unknown").split(",")[0].strip()
        code, obj = classify(payload, ip)
        self._send(code, obj)

    def do_GET(self):  # noqa: N802
        self._send(200, {"ok": True, "models": ["tfidf", "gemini"], "gemini_enabled": bool(os.environ.get("GEMINI_API_KEY"))})
